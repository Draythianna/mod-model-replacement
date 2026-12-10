# Changelog

## v0.3.5

- **Fix: no more crash when the menu opens.** The previous release was built on a VIper menu change (text that shrinks to fit) that made the game crash with a "device removed" error whenever this mod's menu opened. The menu is back to the VIper 0.2.24 one; your keys and settings are kept (VIper 8711262f).

## v0.3.4

- Built on VIper framework 9d713180: menu text that is too long now shrinks, then ends in "…".
- Shorter page title so it fits: "Replace With Game Model".

## v0.3.3

- Fixed: replacing a character picked with Pick nearby character (with Lucia, Mandy or any model)
  did nothing to that character. A model swap only changed the characters the game made
  afterwards; now the picked character is replaced where they stand (and walks on), and picking
  another model or look changes them again. A mission's character that the game won't remove is
  hidden instead.
- New: "Appearance Menu preset..." under With in-game model: put a look saved with the Appearance
  Menu mod (its character and clothes) on the target, including a picked nearby character.
- Appearance Menu presets saved by older versions (one presets.txt file) are listed too.

## v0.3.2

- The ped pickers now say who each character is instead of a bare hash: story characters by name
  ("Mario The Dancer", "Royce"), pedestrians and workers by what they are ("Local, rich, swimwear
  (woman)", "Barista", "Car wash staff"), plus gangs, mission characters and animals ("Golden
  eagle"). About 1,100 ped models are named; the rest show woman / man and their kind when known.
- Pick nearby character shows each person's name and kind (pedestrian, worker, story character,
  ...), marks people placed at an activity spot (dancing, smoking, sitting, working), and gets a
  search box.
- Search finds characters by name, kind or the game's model name ("dancer", "local", "worker",
  "bird", "cs_").

## v0.3.1

- Repository created from the VIper monorepo (`mods/examples/model-replacement`), including the
  Character Swap merge (0.3.0). Same version as the store's v0.3.1.
