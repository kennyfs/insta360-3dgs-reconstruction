// Keeps the camera out of walls, and in walk mode on the floor, using a scene's voxel collision data (voxel.js).
// The controls (joystick.js, fly.js) move the camera freely as before; this runs after them each tick and corrects
// the position, so the touch and mouse controls keep their behaviour and a scene without collision data is unchanged.
//
// Data: "collision": {"url": "scenes/NAME.voxel.json"} in scenes.json, written on a machine with a GPU by
//   splat-transform NAME.sog $(node viewer/tools/collision_args.mjs scenes.json ID) --filter-cluster \
//     --voxel-external-fill 2.0 NAME.voxel.json
// The arguments rotate and move the splats into the viewer's world frame before voxelizing, so the grid is aligned
// with the viewer's axes and +Y is up. On m0c08 the capture route then lies in free space at all 59 points, with a
// floor 1.5 m below (median). The exterior fill's default 1.6 m dilation left 5 route points inside solid voxels near
// the entrance, 2.0 m none; --voxel-carve filled the upper floor, which a 1.6 m capsule cannot reach up the spiral
// stair. "flip": true would read a grid mirrored as (-x, -y, z), as PlayCanvas' frame is.
import * as THREE from "three";
import { loadVoxelCollision } from "./voxel.js?v=12030239";

const RADIUS = 0.2;          // the camera's collision sphere in metres (SuperSplat's fly camera uses the same)
const TELEPORT_M = 3;        // a jump this long in one tick is a jump to a waypoint or a new start: no sweep
const MAX_STEPS = 24;        // sweep steps per tick, each at most half a radius, so a fast move cannot tunnel
const FLOOR_REACH_M = 10;    // walk mode looks this far down for a floor; with none, it holds the height instead of falling
const EYE_DEFAULT_M = 1.5;   // eye height above the floor in walk mode when the start pose gives none
const EYE_RANGE_M = [0.8, 2.2];   // a start pose whose eye height is outside this range is not a person's
const FLOOR_TAU_S = 0.25;    // time constant of the floor height the camera follows in walk mode
const FLOOR_DEADBAND_M = 0.08; // floor height changes smaller than this are not followed
const FOOTPRINT_M = 0.25;   // radius of the floor rays' pattern (one ray in the centre and two rings of eight)
const FOOTPRINT = [[0, 0], ...[0.5, 1].flatMap((f) => [0, 1, 2, 3, 4, 5, 6, 7].map((i) => [f * FOOTPRINT_M * Math.cos((i + f) * Math.PI / 4), f * FOOTPRINT_M * Math.sin((i + f) * Math.PI / 4)]))];
const FLOOR_PERSIST_M = 0.2; // a new floor height is followed once it has held over this much walking
const STEP_M = 0.5;          // the highest floor change walk mode follows (a genkan step on m0c08 needs more than 0.4)

export async function loadCollider(meta) {
  const c = meta?.collision;
  if (!c?.url) return null;
  return new Collider(await loadVoxelCollision(c.url), { flip: !!c.flip });
}

export class Collider {
  constructor(vox, { flip }) {
    this.vox = vox; this.s = flip ? -1 : 1;
    this.from = new THREE.Vector3(); this.has = false; this.eye = EYE_DEFAULT_M; this.floorY = null; this.floorS = null; this.floorT = null; this.devM = 0; this.devSide = 0;
    this.out = { x: 0, y: 0, z: 0 }; this.hs = new Array(FOOTPRINT.length); this.d = new THREE.Vector3(); this.p = new THREE.Vector3();
  }

  // The voxel frame differs from the world by the optional (x, y) mirror only; the mirror is its own inverse.
  _push(p) {
    const s = this.s, o = this.out;
    if (!this.vox.querySphere(s * p.x, s * p.y, p.z, RADIUS, o)) return false;
    p.x += s * o.x; p.y += s * o.y; p.z += o.z;
    return true;
  }

  // Distance from p down to the floor, or null when there is none within reach. A splat floor is thin and has holes a
  // voxel or two wide, and one ray through such a hole finds the storey below (on m0c08, 18 of 58 route legs were
  // blocked that way). The highest of several rays is no better: it stands on the edge of a table beside the camera
  // (15 legs blocked). So cast nine rays over the camera's footprint and take the median: holes and furniture edges are
  // both a minority of the rays. A ray that finds nothing counts as the deepest.
  _floor(p) {
    const s = this.s, hs = this.hs;
    for (let i = 0; i < FOOTPRINT.length; i++) {
      const [dx, dz] = FOOTPRINT[i], hit = this.vox.queryRay(s * (p.x + dx), s * p.y, p.z + dz, 0, -s, 0, FLOOR_REACH_M);
      hs[i] = hit ? p.y - s * hit.y : Infinity;
    }
    hs.sort((a, b) => a - b);
    const h = hs[FOOTPRINT.length >> 1];
    return h === Infinity ? null : h;
  }

  // Remember the eye height of a pose meant to be stood at (the start of a scene, a waypoint): the capture route was
  // filmed at a person's height, so walking keeps the camera at the height the scene was seen from.
  stand(pos) {
    const h = this._floor(pos);
    if (h !== null && h >= EYE_RANGE_M[0] && h <= EYE_RANGE_M[1]) this.eye = h;
    // A pose over a hole in the floor data finds a floor far below or none: assume it is at eye height instead.
    this.floorY = pos.y - (h !== null && h <= EYE_RANGE_M[1] ? h : this.eye); this.floorS = this.floorT = this.floorY; this.devM = 0; this.devSide = 0;
    this.from.copy(pos); this.has = true;
  }

  // Call once per tick after the controls moved the camera. Returns true when it changed the camera's position.
  apply(camera, dt, walk) {
    const pos = camera.position;
    if (!this.has || pos.distanceTo(this.from) > TELEPORT_M) { this.stand(pos); return false; }
    const before = this.p.copy(pos);
    // Sweep from the last corrected position towards where the controls put the camera, pushing out of walls at each
    // step; sliding along a wall falls out of the push-out, which only removes the part of the motion into the wall.
    const d = this.d.subVectors(pos, this.from), len = d.length();
    const n = Math.min(MAX_STEPS, Math.max(1, Math.ceil(len / (RADIUS * 0.5))));
    pos.copy(this.from);
    d.divideScalar(n);
    for (let i = 0; i < n; i++) { pos.add(d); this._push(pos); }
    if (walk) {
      // Hold the eye at `eye` above the floor. Over a hole in the data (no floor within reach) the height is held, so
      // the camera cannot drop out of the scene.
      let h = this._floor(pos);
      // Without this, pushing against a shoe cupboard or a window sill would climb it, since its top is a floor
      // within reach. Measured on m0c08 before the check: walking into the walls at the entrance rose by 0.5-0.9 m.
      if (h !== null && this.floorY !== null && pos.y - h > this.floorY + STEP_M) {
        pos.x = this.from.x; pos.z = this.from.z; h = this._floor(pos);
      }
      // A floor that drops by more than a step is more often a hole in the data than a ledge: near m0c08's entrance
      // the floor is missing over metres, and falling there left the camera under the floor, unable to step back up.
      // Walk on at the old floor's height instead; stairs go down a step at a time.
      if (this.floorY !== null && (h === null || pos.y - h < this.floorY - STEP_M)) h = pos.y - this.floorY;
      if (h !== null) this.floorY = pos.y - h;
      // The camera follows the floor through a deadband, a persistence test and a low-pass filter. A splat floor is
      // uneven, and following it directly bobbed the camera 8.4 cm per metre walked on m0c08's flat route legs
      // (50 cm/s at 6 m/s), which the owner saw as constant shaking; with these 3.9 cm per metre. The price is lag on
      // stairs: at 6 m/s up m0c08's stair the camera runs about 0.5 m below the capture height and catches up a
      // quarter second after the top. The step and hole checks above use the raw floor, so that lag is not taken
      // for a wall.
      if (this.floorY !== null) {
        // A real floor is flat and a stair step is 15 cm or more, so changes within FLOOR_DEADBAND_M are noise. Larger
        // ones are followed only once the floor has stayed above (or below) the followed height over FLOOR_PERSIST_M
        // of walking: the median of the rays still jumps between the floor and a floater or a low object for a tick
        // or two (10-45 cm on m0c08), while a step or a stair keeps the floor on one side.
        const moved = Math.hypot(pos.x - this.from.x, pos.z - this.from.z), dev = this.floorY - (this.floorT ?? this.floorY);
        const side = Math.abs(dev) <= FLOOR_DEADBAND_M ? 0 : Math.sign(dev);
        if (this.floorT === null) this.floorT = this.floorY;
        else if (side === 0) this.devM = 0;
        else if (side === this.devSide && (this.devM += moved) >= FLOOR_PERSIST_M) { this.floorT = this.floorY; this.devM = 0; }
        else if (side !== this.devSide) this.devM = moved;
        this.devSide = side;
        this.floorS = this.floorS ?? this.floorT;
        this.floorS += (this.floorT - this.floorS) * (1 - Math.exp(-dt / FLOOR_TAU_S));
        pos.y = this.floorS + this.eye;
      }
      this._push(pos);
    }
    this.from.copy(pos);
    return !pos.equals(before);
  }
}
