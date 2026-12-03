// collision_args.mjs SCENES_JSON SCENE_ID: print the splat-transform arguments that voxelize a scene in the viewer's
// world frame (see collide.js): the scene's rotation as PlayCanvas Euler angles, its translation, and a seed point on
// the capture route, where the carve starts and which must be walkable.
//   node viewer/tools/collision_args.mjs ~/toyo_view/scenes.json m0c08
// splat-transform applies -r then -t, which is the viewer's world = quat * p + pos.
import { readFileSync } from "node:fs";

const [file, id] = process.argv.slice(2);
const scene = JSON.parse(readFileSync(file, "utf8")).find((s) => s.id === id);
if (!scene) throw new Error(`no scene ${id}`);
// splat-transform reads a SOG file into PlayCanvas' frame, which turns the file's (x, y) into (-x, -y) (a half turn
// about Z), and rotates after that. The viewer rotates the file's own coordinates, so undo the half turn first:
// rotate by quat * (half turn about Z) = (qy, -qx, qw, -qz). Checked on m0c08: without it the capture route sat
// in solid voxels; the means of the transformed splats then matched the viewer's frame only up to that half turn.
const [x, y, z, w] = ((q) => [q[1], -q[0], q[3], -q[2]])(scene.quat);
// PlayCanvas' Quat.setFromEulerAngles composes the same way as three.js' Euler order "ZYX" (rotate about X first,
// then Y, then Z), so invert that: from the rotation matrix, ey = asin(-m20), ex = atan2(m21, m22), ez = atan2(m10, m00).
const m00 = 1 - 2 * (y * y + z * z), m10 = 2 * (x * y + w * z), m20 = 2 * (x * z - w * y);
const m21 = 2 * (y * z + w * x), m22 = 1 - 2 * (x * x + y * y);
const deg = (r) => ((r * 180) / Math.PI).toFixed(4);
const ey = Math.asin(Math.max(-1, Math.min(1, -m20))), ex = Math.atan2(m21, m22), ez = Math.atan2(m10, m00);
const seed = (scene.start ?? scene.waypoints?.[0]).pos;
// The "=" form keeps a negative first value from being read as an option.
console.log(`--rotate=${deg(ex)},${deg(ey)},${deg(ez)} --translate=${scene.pos.join(",")} --seed-pos=${seed.join(",")}`);
