# Coverage index: しゃくなげ學校 (旧鎌掛小学校) recording 371

The building: a two-storey wooden school built in 1930 (Showa 5), closed in 2001, and since run by an NPO as
「しゃくなげ學校」. It was the model for the school in the anime 「中二病でも恋がしたい！」; the 2F room with the black floor mat
is set up as the anime's club room (banner 「極東魔術昼寝結社の夏」), with anime standees, plushes and fan drawings that must
be KEPT (the CLIP real-person filter matters there). No published dimensions were found; scale comes from standard
classroom dimensions.

Source: `VID_20260628_120306_{00,10}_371.insv`, 24 fps, 459.25 s, 11,022 / 11,021 frames.
Built from crude equirect keyframe proxies (`scripts/make_proxies.sh`, GOP 12, so one proxy every 0.5 s) and contact sheets
at 3 s steps (`GOP=12 scripts/contact_sheets.py`). Room names are guesses from the images; floors will be checked
against SfM heights.

The whole recording is indoors. Windows show greenery outside, but the camera never leaves the building.

| time (s) | floor | what is seen |
|---|---|---|
| 0–30 | 1F | classroom with pupils' desks and a blackboard (start of recording) |
| 30–57 | 1F | room used as an exhibition of wooden tools and crafts, shelves along the walls |
| 57–66 | 1F | doorway and corridor |
| 66–105 | 1F | exhibition rooms: shelves of pottery and tools, calligraphy panels (75–90) |
| 105–147 | 1F | corridor with bulletin boards and posters, side rooms (office-like) |
| 150–180 | 1F | large hall with court lines on the floor and fluorescent lights (assembly hall or gym) |
| 180–195 | 1F | corridor, partly concrete floor |
| 195–215 | 1F | small rooms, one with a bed (nurse's room?) |
| 216–240 | 1F | washroom or toilet area with blue partitions, narrow spaces |
| 240–262 | 1F | window-side corridor; piano at about 249 s; staff room (職員室) behind glass doors on the left at 252–255 s |
| 264–285 | 1F | rooms with display cases and a table |
| 288–315 | 1F | cluttered storage-like room (blue tarp, boxes) |
| 318–345 | 1F→2F | wooden staircase |
| 345–363 | 2F | corridor and a room with bare floor boards |
| 366–393 | 2F | room with a large black floor mat marked with yellow arrows, blackboard, a standee-like figure at 375 s |
| 396–415 | 2F | window-side corridor |
| 417–435 | 2F | classroom with desks and a blackboard (looks similar to the 1F classroom at 0–30 s) |
| 435–459 | 2F | large room or hall; the recording ends with the photographer's face close to the lens (459 s) |

## People
- The photographer (dark jacket with a light logo, black hair) is at the bottom of every frame on the lens 0 side.
- At 192 s and 459 s the photographer's face is close to the lens.
- No passers-by are obvious at contact-sheet scale. The person detector will tell.
- Possible standee or figure at 375 s (2F room with the black mat). Keep it unless it is a real person.

## Risks for SfM
- 1F and 2F are linked only by one pass through the staircase (318–345 s). Check that scale and heights stay consistent across it.
- Look-alike rooms: the 1F classroom (0–30 s) and the 2F classroom (417–435 s); corridors on both floors. Check every
  long-gap retrieval link.
- Narrow spaces (216–240 s toilets) and the photographer very close to the lens.

## People, verified by the user (2026-12-01, after watching the whole video)
- Real people: the photographer, the photographer's reflections in mirrors and window glass, and ONE staff member seated
  at a desk in the 1F staff room (職員室) of the two-storey wooden main building. Nobody else.
- Staff member: seen through the staff room's glass sliding doors from the corridor at about 252.5–254.0 s (player 4:13),
  on the left of the walking direction (view L1R; box centre near x 790, y 800 at 253 s, about 100 px tall).
  He sits still, so he must be masked in every view that sees him (3D volume, `scripts/static_person_mask.py`), not
  only where the detector fires.
- Photographer reflections: grey top with a black backpack, at L0R 184 s (window), 280 s, 410 s, 453 s (mirrors) and
  possibly more.
- Everything else the detector reports (furniture, bags, tarp, plushes, standees, posters) is NOT a person.
