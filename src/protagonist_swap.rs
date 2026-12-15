//! Native own-body / own-skeleton protagonist swap for GTA VI 1.0.2.1.
//!
//! Instead of stretching another character's mesh onto Jason's or Lucia's skeleton or installing a
//! global model redirect (which collides with cutscenes and ambient/mission spawns), this module
//! spawns a real native `CPed` of the chosen story character or ped archetype, transfers player
//! control via GTA VI's own `CHANGE_PLAYER_PED` (`Game::switch_player_to`), and preserves full
//! protagonist gameplay:
//! - Real native `crSkeleton`, height, proportions, body build, and default outfit (`ModelOutfit`),
//! - Full combat, weapon wheel, cover, melee, driving, swimming, climbing, HUD, phone, radar,
//!   wanted level, stamina, and focus (transferred natively by `CHANGE_PLAYER_PED`),
//! - Bidirectional weapon / ammo / clip / held-weapon / body-armor / health / max-health transfer,
//! - Live voice selection (**Keep Protagonist Voice** vs **Target Character Voice**) via GTA VI's
//!   `audSpeechAudioEntity` voice slot,
//! - Mission & cutscene safety (auto-restores original Jason/Lucia during cutscenes, auto-reapplies
//!   afterwards; recovers cleanly from death/hospital respawn, protagonist switches, and save/load).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
#[cfg(not(test))]
use core::sync::atomic::{AtomicU8, Ordering};

use viper::appearance::ModelOutfit;
use viper::items::Item as InvItem;
use viper::weapons::{HANDS, UNARMED};
use viper::{DamageType, Error, Game, Model, Ped, ScriptHandle, Weapon};
use viper_rt::engine::{self, entity_id, plausible, rd};
use viper_rt::link::game_addr;

use crate::{ped_model_label, ped_names, JASON, LUCIA, TR};

/// How far to the side the new ped spawns before swapping positions with the current ped.
const SPAWN_SIDE_OFFSET: f32 = 1.6;
/// Grace period (ms) after a cutscene ends, respawn finishes, or protagonist switch settles before
/// re-applying an active protagonist swap.
const RESUME_SETTLE_MS: u64 = 1_500;
/// Cooldown (ms) between retries if streaming/world state deferred a swap.
const RETRY_DELAY_MS: u64 = 250;
/// Maximum time (ms) we keep retrying deferred weapon clip/ammo/draw sync after a swap.
const LOADOUT_SYNC_TIMEOUT_MS: u64 = 4_500;
/// Maximum number of voice-apply attempts after spawn (the audio component initializes async).
const VOICE_MAX_RETRIES: u8 = 40;
/// Minimum max health floor when transferring vitals to a spawned ped.
const MIN_PROTAGONIST_MAX_HEALTH: i32 = 100;

/// Iconic GTA VI story cast shown first in the Story Characters browser (followed alphabetically
/// by the rest of the 350+ story cast from [`ped_names::NAMED`]).
pub const FEATURED_STORY: &[u64] = &[
    0x1AC3_3233_2A7E_7C3F, // Boobie Ike (cs_boobie_ike)
    0xB691_2A80_ED6C_91A8, // Brian Heder (cs_brian_heder)
    0x78B2_6FDE_4636_0CD8, // Cal (cs_cal)
    0x7BEC_E054_2858_499B, // Dre'Quan (cs_drequan)
    0x0520_920F_DF95_1443, // Raul (cs_raul)
    0x83B2_F7D6_6155_D398, // Bae-Luxe (cs_nastydimez_baelux)
    0x607D_06DA_3E30_8A2C, // Roxy (cs_nastydimez_roxyrashad)
    0x9546_0BFD_B390_7738, // Mandy (cs_mandy)
    0x6307_3D1E_E4A0_783A, // Vicki (cs_vicki)
    0x02DF_496E_0482_EB58, // Lori Heder (cs_lori_heder)
    0x0FEB_4E18_559A_AB0E, // Big Mike (cs_big_mike)
    0x1210_D94B_BFEF_7B56, // Diego Lamora (cs_diego_lamora)
    0x05E3_4E14_2A69_AB81, // Mendez (cs_mendez)
    0x014A_EF14_8363_5512, // Luis (cs_luis)
    0x0FD3_5875_F1E1_407E, // Floyd Martin (cs_floyd_martin)
];

/// Config key in `[mod]` for the saved protagonist swap model (`""` / `"off"` = vanilla).
pub const CFG_SWAP_KEY: &str = "protagonist_swap";
/// Config key in `[mod]` for voice handling (`"protagonist"` | `"target"`).
pub const CFG_VOICE_KEY: &str = "protagonist_voice";
/// Store keys used when `"Remember rules between sessions"` is enabled.
pub const STORE_SWAP_KEY: &str = "swap.protagonist_model";
pub const STORE_VOICE_KEY: &str = "swap.protagonist_voice";

/// Voice handling while playing as another character's native ped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VoiceMode {
    /// Keep Jason's / Lucia's native protagonist voice bank on the swapped ped.
    #[default]
    Protagonist,
    /// Use the target character's own native voice bank.
    Target,
}

impl VoiceMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "target" | "character" | "npc" | "native" => Self::Target,
            _ => Self::Protagonist,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Protagonist => "protagonist",
            Self::Target => "target",
        }
    }

    pub fn toggle(self) -> Self {
        match self {
            Self::Protagonist => Self::Target,
            Self::Target => Self::Protagonist,
        }
    }

    pub fn label(self) -> String {
        match self {
            Self::Protagonist => TR.t("protagonist.voice_protagonist"),
            Self::Target => TR.t("protagonist.voice_target"),
        }
    }
}

fn story_label(hash: u64) -> String {
    if let Ok(i) = ped_names::NAMED.binary_search_by_key(&hash, |e| e.0) {
        return String::from(ped_names::NAMED[i].3);
    }
    format!("Story {:08X}", hash as u32)
}

/// Builds the browsable **Story Characters** list: featured story leads first, then every other
/// story character (`kind == 13`) sorted alphabetically. When `live_models` is non-empty, only
/// models defined by the running game build are included (and any live `kind == 13` models not in
/// `NAMED` are appended too).
pub fn story_roster(live_models: &[Model]) -> Vec<(String, Model)> {
    let mut live_hashes: Vec<u64> = live_models.iter().map(|m| m.hash()).collect();
    live_hashes.sort_unstable();
    let is_live = |h: u64| live_hashes.is_empty() || live_hashes.binary_search(&h).is_ok();

    let mut featured: Vec<(String, Model)> = Vec::new();
    let mut rest: Vec<(String, Model)> = Vec::new();

    for &h in FEATURED_STORY {
        if is_live(h) {
            featured.push((story_label(h), Model::from_hash(h)));
        }
    }

    for &(h, _game_name, kind, _label) in ped_names::NAMED {
        if kind != 13 || FEATURED_STORY.contains(&h) || !is_live(h) {
            continue;
        }
        rest.push((story_label(h), Model::from_hash(h)));
    }

    for &(h, kind) in ped_names::UNNAMED {
        if kind != 13 || FEATURED_STORY.contains(&h) || !is_live(h) {
            continue;
        }
        rest.push((story_label(h), Model::from_hash(h)));
    }

    rest.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
    featured.extend(rest);
    featured
}

/// Returns `true` if `model` is Jason or Lucia.
pub fn is_vanilla_lead(model: Model) -> bool {
    model.hash() == JASON.hash() || model.hash() == LUCIA.hash()
}

/// Signature-verified GTA VI 1.0.2.1 ped voice reader/setter via `audSpeechAudioEntity`.
pub mod voice {
    use super::*;

    #[cfg(not(test))]
    struct Sig {
        rva: u32,
        bytes: &'static [u8],
    }

    /// `PedEcs_GetSpeechAudioEntity(ecs_id: u32) -> audSpeechAudioEntity*`
    const GET_SPEECH_ENTITY_RVA: u32 = 0x0500_9180;
    /// `audVoice_SetVoiceNameHash(voice_slot: usize, hash: *const u32, force: u8, overwrite: u8) -> u8`
    const SET_VOICE_HASH_RVA: u32 = 0x00D4_5D80;

    #[cfg(not(test))]
    const SIGS: [Sig; 3] = [
        Sig {
            rva: GET_SPEECH_ENTITY_RVA,
            bytes: &[
                0x48, 0x83, 0xEC, 0x28, 0xE8, 0x27, 0x9F, 0xDC, 0xFF, 0x48, 0x85, 0xC0, 0x74,
                0x0C, 0x48, 0x89,
            ],
        },
        Sig {
            rva: 0x0034_FA30,
            bytes: &[
                0x48, 0x85, 0xC9, 0x74, 0x05, 0x8B, 0x41, 0x08, 0xEB, 0x02, 0x31, 0xC0, 0x89,
                0x02, 0xC3,
            ],
        },
        Sig {
            rva: SET_VOICE_HASH_RVA,
            bytes: &[
                0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x38, 0x4C, 0x8D, 0x74, 0x24,
                0x28, 0x48, 0x89,
            ],
        },
    ];

    /// `0` = unchecked, `1` = build matches, `2` = unknown build.
    #[cfg(not(test))]
    static CHECKED: AtomicU8 = AtomicU8::new(0);

    pub fn supported() -> bool {
        #[cfg(test)]
        {
            false
        }
        #[cfg(not(test))]
        match CHECKED.load(Ordering::Relaxed) {
            1 => true,
            2 => false,
            _ => {
                let ok = SIGS.iter().all(|s| {
                    // SAFETY: verified RVAs inside the game image.
                    let have = unsafe {
                        core::slice::from_raw_parts(game_addr(s.rva) as *const u8, s.bytes.len())
                    };
                    have == s.bytes
                });
                CHECKED.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
                if !ok {
                    viper::log!(
                        "model-replacement: protagonist voice transfer off (unknown game build)"
                    );
                }
                ok
            }
        }
    }

    /// Returns the mutable voice slot pointer (`speech->vtable[0x48/8](speech)`) for a live `CPed`.
    ///
    /// # Safety
    /// `ped` must be a live `CPed` and [`supported`] must be true.
    unsafe fn voice_slot(ped: usize) -> usize {
        let get_speech: extern "C" fn(u32) -> usize =
            core::mem::transmute(game_addr(GET_SPEECH_ENTITY_RVA));
        let speech = get_speech(entity_id(ped));
        if !plausible(speech) {
            return 0;
        }
        let vt = rd::<usize>(speech);
        if !plausible(vt) {
            return 0;
        }
        let get_slot_ptr = rd::<usize>(vt + 0x48);
        if !plausible(get_slot_ptr) {
            return 0;
        }
        let get_slot: extern "C" fn(usize) -> usize = core::mem::transmute(get_slot_ptr);
        let slot = get_slot(speech);
        if plausible(slot) {
            slot
        } else {
            0
        }
    }

    /// Reads the ped's current voice name hash (`None` if unavailable or unset/0).
    pub fn read_voice_hash(ped: usize) -> Option<u32> {
        if !supported() || !plausible(ped) {
            return None;
        }
        // SAFETY: `supported` verified signatures; every pointer is checked `plausible`.
        unsafe {
            let slot = voice_slot(ped);
            if slot == 0 {
                return None;
            }
            let data = rd::<usize>(slot + 0x20);
            if !plausible(data) {
                return None;
            }
            let h = rd::<u32>(data + 0x08);
            (h != 0).then_some(h)
        }
    }

    /// Assigns `voice_hash` to `ped`'s `audSpeechAudioEntity` voice slot.
    pub fn apply_voice_hash(ped: usize, voice_hash: u32) -> bool {
        if voice_hash == 0 || !supported() || !plausible(ped) {
            return false;
        }
        // SAFETY: `supported` verified signatures; `voice_slot` validated pointers; called only
        // between world update jobs.
        unsafe {
            let slot = voice_slot(ped);
            if slot == 0 {
                return false;
            }
            let set_voice: extern "C" fn(usize, *const u32, u8, u8) -> u8 =
                core::mem::transmute(game_addr(SET_VOICE_HASH_RVA));
            set_voice(slot, &voice_hash, 1, 1) != 0
        }
    }
}

/// Captured protagonist weapons, ammo, clips, armor, and vitals transferred across swaps.
#[derive(Clone, Debug, Default)]
pub struct LoadoutSnapshot {
    pub health: i32,
    pub max_health: i32,
    pub can_ragdoll: bool,
    pub carry_limits_lifted: bool,
    pub body_armor: u32,
    /// `(weapon_hash, carried_ammo, clip_rounds)`
    pub weapons: Vec<(u32, u32, u32)>,
    pub held_weapon: Option<u32>,
}

impl LoadoutSnapshot {
    pub fn capture(ped: &Ped<'_>) -> Self {
        let ptr = ped.entity().address();
        let health = ped.health().unwrap_or(200);
        let max_health = ped.max_health().unwrap_or(200).max(MIN_PROTAGONIST_MAX_HEALTH);
        let can_ragdoll = ped.can_ragdoll().unwrap_or(true);
        let carry_limits_lifted =
            unsafe { engine::carry_limits_lifted(ptr) }.unwrap_or(false);
        let body_armor = ped.item_count(InvItem::BODY_ARMOR).unwrap_or(0);
        let held_weapon = ped.weapon_in_hand().ok().flatten().map(|w| w.hash());

        let mut weapons = Vec::new();
        for w in engine::weapon_items() {
            if w.hash == HANDS.hash() || w.hash == UNARMED.hash() {
                continue;
            }
            let weapon = Weapon::from_hash(w.hash);
            if ped.has_weapon(weapon).unwrap_or(false) {
                let ammo = ped.ammo(weapon).unwrap_or(0);
                let clip = ped.clip(weapon).unwrap_or(0);
                weapons.push((w.hash, ammo, clip));
            }
        }

        Self {
            health,
            max_health,
            can_ragdoll,
            carry_limits_lifted,
            body_armor,
            weapons,
            held_weapon,
        }
    }

    /// Immediately transfers vitals, combat capability, body armor, and queues all weapons into
    /// `dst`'s inventory.
    pub fn apply_immediate(&self, dst: &Ped<'_>) {
        let ptr = dst.entity().address();
        let target_max = self.max_health.max(MIN_PROTAGONIST_MAX_HEALTH);
        let _ = dst.set_max_health(target_max);
        let clamped_hp = self.health.clamp(1, target_max);
        let _ = dst.set_health(clamped_hp);
        let _ = dst.set_can_ragdoll(self.can_ragdoll);

        // SAFETY: `dst` is a live ped obtained this tick.
        unsafe {
            if engine::weapons_enabled(ptr) == Some(false) {
                engine::enable_weapons(ptr);
            }
            if self.carry_limits_lifted {
                let _ = engine::set_carry_limits_lifted(ptr, true);
            }
            let inv = engine::inventory(ptr);
            if inv != 0 {
                for &(hash, ammo, _clip) in &self.weapons {
                    if !dst.has_weapon(Weapon::from_hash(hash)).unwrap_or(false) {
                        let _ = engine::add_weapon_item(inv, hash, ammo);
                    }
                }
            }
        }

        if self.body_armor > 0 {
            let have = dst.item_count(InvItem::BODY_ARMOR).unwrap_or(0);
            if self.body_armor > have {
                let _ = dst.give_item(InvItem::BODY_ARMOR, self.body_armor - have);
            }
        }
    }
}

struct PendingLoadoutSync {
    ped: ScriptHandle,
    snapshot: LoadoutSnapshot,
    synced_weapons: Vec<u32>,
    held_drawn: bool,
    started_ms: u64,
}

impl PendingLoadoutSync {
    fn new(ped: ScriptHandle, snapshot: LoadoutSnapshot, now_ms: u64) -> Self {
        Self {
            ped,
            snapshot,
            synced_weapons: Vec::new(),
            held_drawn: false,
            started_ms: now_ms,
        }
    }

    /// Returns `true` when finished (or timed out / ped gone).
    fn tick(&mut self, g: &Game<'_>, now_ms: u64) -> bool {
        if now_ms.saturating_sub(self.started_ms) > LOADOUT_SYNC_TIMEOUT_MS {
            return true;
        }
        let Some(ped) = g.ped_from_handle(self.ped) else {
            return true;
        };
        let ptr = ped.entity().address();
        unsafe {
            if engine::weapons_enabled(ptr) == Some(false) {
                engine::enable_weapons(ptr);
            }
        }

        let mut all_synced = true;
        for &(hash, ammo, clip) in &self.snapshot.weapons {
            if self.synced_weapons.contains(&hash) {
                continue;
            }
            let w = Weapon::from_hash(hash);
            if !ped.has_weapon(w).unwrap_or(false) {
                all_synced = false;
                continue;
            }
            if ammo > 0 {
                let _ = ped.set_ammo(w, ammo);
            }
            if clip > 0 {
                let _ = ped.set_clip(w, clip);
            }
            self.synced_weapons.push(hash);
        }

        if !self.held_drawn {
            if let Some(held) = self.snapshot.held_weapon {
                let w = Weapon::from_hash(held);
                if ped.has_weapon(w).unwrap_or(false) {
                    let _ = ped.select_weapon(w);
                    self.held_drawn = true;
                } else {
                    all_synced = false;
                }
            } else {
                self.held_drawn = true;
            }
        }

        all_synced && self.held_drawn
    }
}

/// Live state of an active own-skeleton protagonist swap.
struct ActiveSwap {
    target_model: Model,
    swapped_handle: ScriptHandle,
    original_handle: ScriptHandle,
    original_model: Model,
    original_was_ragdoll: bool,
    original_proofs: [bool; DamageType::COUNT],
    protagonist_voice: Option<u32>,
    target_voice: Option<u32>,
    voice_applied: Option<VoiceMode>,
    voice_retries: u8,
    outfit: Option<ModelOutfit>,
    outfit_applied: bool,
}

/// Outcome of a user-initiated protagonist swap action (for notifications / UI).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapRequestOutcome {
    /// Swapped immediately (or queued while streaming).
    Requested,
    /// Queued and will complete the instant the player exits their vehicle.
    DeferredInVehicle,
    /// Reverted back to vanilla Jason / Lucia.
    Reverted,
}

/// Manages native own-body / own-skeleton protagonist swaps cleanly across cutscenes, missions,
/// death/respawn, protagonist switches, and vehicle transitions.
pub struct ProtagonistSwap {
    desired: Option<Model>,
    voice_mode: VoiceMode,
    active: Option<ActiveSwap>,
    pending_loadout: Option<PendingLoadoutSync>,
    pending_revert: bool,
    paused_for_cutscene: bool,
    waiting_for_respawn: bool,
    resume_after_ms: u64,
    retry_after_ms: u64,
    vehicle_notice_sent: bool,
    last_lead_model: Option<Model>,
}

impl Default for ProtagonistSwap {
    fn default() -> Self {
        Self {
            desired: None,
            voice_mode: VoiceMode::Protagonist,
            active: None,
            pending_loadout: None,
            pending_revert: false,
            paused_for_cutscene: false,
            waiting_for_respawn: false,
            resume_after_ms: 0,
            retry_after_ms: 0,
            vehicle_notice_sent: false,
            last_lead_model: None,
        }
    }
}

impl ProtagonistSwap {
    pub fn desired(&self) -> Option<Model> {
        self.desired
    }

    pub fn is_active(&self) -> bool {
        self.active.is_some()
    }

    pub fn is_enabled(&self) -> bool {
        self.desired.is_some()
    }

    pub fn voice_mode(&self) -> VoiceMode {
        self.voice_mode
    }

    pub fn active_model(&self) -> Option<Model> {
        self.active.as_ref().map(|a| a.target_model)
    }

    pub fn original_handle(&self) -> Option<ScriptHandle> {
        self.active.as_ref().map(|a| a.original_handle)
    }

    pub fn summary_label(&self) -> String {
        match self.desired {
            Some(m) => {
                let name = ped_model_label(m);
                if self.active.as_ref().is_some_and(|a| a.target_model == m) {
                    TR.f("protagonist.summary_active", &[("model", &name)])
                } else {
                    TR.f("protagonist.summary_pending", &[("model", &name)])
                }
            }
            None => TR.t("protagonist.off"),
        }
    }

    /// Configures desired state at startup (before the world is ready; `tick` performs the swap).
    pub fn configure_startup(&mut self, desired: Option<Model>, voice: VoiceMode) {
        self.desired = desired;
        self.voice_mode = voice;
        self.vehicle_notice_sent = false;
        self.paused_for_cutscene = false;
        self.waiting_for_respawn = false;
    }

    /// Requests swapping the player into `model` using its real native body and skeleton.
    pub fn request(&mut self, g: &Game<'_>, model: Model) -> SwapRequestOutcome {
        if self
            .active
            .as_ref()
            .is_some_and(|a| a.original_model == model)
        {
            let _ = self.revert(g);
            return SwapRequestOutcome::Reverted;
        }
        self.desired = Some(model);
        self.pending_revert = false;
        self.paused_for_cutscene = false;
        self.waiting_for_respawn = false;
        self.vehicle_notice_sent = false;
        self.retry_after_ms = 0;

        if let Ok(me) = g.player() {
            if me.vehicle().ok().flatten().is_some() {
                self.vehicle_notice_sent = true;
                return SwapRequestOutcome::DeferredInVehicle;
            }
        }
        self.try_apply_now(g);
        SwapRequestOutcome::Requested
    }

    /// Switches voice mode live (`Keep Protagonist Voice` vs `Target Character Voice`).
    pub fn set_voice_mode(&mut self, g: &Game<'_>, mode: VoiceMode) {
        self.voice_mode = mode;
        if let Some(act) = &mut self.active {
            act.voice_applied = None;
            act.voice_retries = 0;
        }
        self.tick_voice(g);
    }

    /// Reverts back to the vanilla protagonist (Jason / Lucia) and disables protagonist swap.
    pub fn revert(&mut self, g: &Game<'_>) -> bool {
        self.desired = None;
        self.paused_for_cutscene = false;
        self.waiting_for_respawn = false;
        self.vehicle_notice_sent = false;
        if self.active.is_none() {
            self.pending_revert = false;
            return false;
        }
        if let Ok(me) = g.player() {
            if me.vehicle().ok().flatten().is_some() {
                self.pending_revert = true;
                return false;
            }
        }
        self.pending_revert = false;
        self.restore_to_original(g, "user revert")
    }

    /// Clean shutdown on mod unload: restores Jason / Lucia cleanly.
    pub fn shutdown(&mut self, g: &Game<'_>) {
        let _ = self.revert(g);
    }

    /// Per-frame tick (called from `g.every(0, ...)`).
    pub fn tick(&mut self, g: &Game<'_>) {
        let now = g.now_ms();

        // 1. Deferred loadout sync (ammo, clips, held weapon).
        if let Some(mut sync) = self.pending_loadout.take() {
            if !sync.tick(g, now) {
                self.pending_loadout = Some(sync);
            }
        }

        // 2. Cutscene / mission safety: NEVER hold a non-vanilla ped inside a cutscene!
        let cutscene = g.cutscene_active();
        if cutscene {
            if self.active.is_some() {
                viper::log!(
                    "model-replacement: protagonist-swap pausing for cutscene -> restoring vanilla lead"
                );
                let _ = self.restore_to_original(g, "cutscene start");
                self.paused_for_cutscene = true;
            }
            return;
        } else if self.paused_for_cutscene {
            self.paused_for_cutscene = false;
            self.resume_after_ms = now + RESUME_SETTLE_MS;
            viper::log!(
                "model-replacement: cutscene ended; re-applying protagonist swap after settle"
            );
        }

        let Ok(me) = g.player() else { return };
        let Ok(my_handle) = me.entity().handle() else { return };
        let my_model = me.model().ok();

        if let Some(m) = my_model {
            if is_vanilla_lead(m) {
                self.last_lead_model = Some(m);
            }
        }

        // 3. Death / hospital respawn handling.
        let dead = me.death_state().map(|d| d.is_dead()).unwrap_or(false);
        if dead {
            if self.active.is_some() {
                viper::log!(
                    "model-replacement: player died while swapped; waiting for hospital respawn"
                );
                // Do not delete the dying ped mid-death-cam; unhide original if still around so
                // the game can cleanly recycle or respawn.
                if let Some(act) = self.active.take() {
                    self.unprotect_original(g, &act);
                }
                self.pending_loadout = None;
                self.waiting_for_respawn = true;
            }
            return;
        } else if self.waiting_for_respawn {
            self.waiting_for_respawn = false;
            self.resume_after_ms = now + RESUME_SETTLE_MS;
            viper::log!("model-replacement: player respawned; re-applying protagonist swap");
        }

        // 4. Detect external protagonist switch (Jason <-> Lucia) or save-load while swapped.
        if let Some(act) = &self.active {
            if my_handle != act.swapped_handle {
                let stale = act.swapped_handle;
                let was_orig = my_handle == act.original_handle;
                viper::log!(
                    "model-replacement: player handle changed externally (back_to_orig={was_orig}); refreshing protagonist swap state"
                );
                let old = self.active.take().unwrap();
                self.unprotect_original(g, &old);
                if let Some(p) = g.ped_from_handle(stale) {
                    if p.entity().handle().ok() != Some(my_handle) {
                        let _ = p.entity().delete();
                    }
                }
                self.pending_loadout = None;
                if self.desired.is_some() {
                    self.resume_after_ms = now + RESUME_SETTLE_MS;
                }
            }
        }

        // 5. Maintain active swap (outfit streaming, voice enforcement, parked original protection).
        if self.pending_revert && self.active.is_some() && me.vehicle().ok().flatten().is_none() {
            self.pending_revert = false;
            let _ = self.restore_to_original(g, "deferred user revert");
            return;
        }
        if self.active.is_some() {
            self.tick_active_maintenance(g);
        }

        // 6. Apply desired swap (or switch to a newly requested model) once settled.
        let Some(want) = self.desired else { return };
        if self.active.as_ref().is_some_and(|a| a.target_model == want) {
            return;
        }
        if now < self.resume_after_ms || now < self.retry_after_ms {
            return;
        }
        if me.vehicle().ok().flatten().is_some() {
            if !self.vehicle_notice_sent {
                self.vehicle_notice_sent = true;
                let _ = g.notify(&TR.t("notify.protagonist_exit_vehicle"));
            }
            self.retry_after_ms = now + RETRY_DELAY_MS;
            return;
        }
        self.vehicle_notice_sent = false;
        self.try_apply_now(g);
    }

    fn tick_active_maintenance(&mut self, g: &Game<'_>) {
        // Keep parked original invisible & safe if still in the world.
        if let Some(act) = &self.active {
            if let Some(orig) = g.ped_from_handle(act.original_handle) {
                if orig.entity().alpha().ok() != Some(0) {
                    let _ = orig.set_alpha(0);
                }
            }
        }

        // Stream & apply target model's default outfit once ready (ensures cs_* / ambient peds
        // never render naked or invisible even if defer_dress raced switch_player_to).
        if let Some(act) = &mut self.active {
            if !act.outfit_applied {
                let mo = match act.outfit {
                    Some(o) => Some(o),
                    None => {
                        let o = ModelOutfit::default_for(g, act.target_model).ok();
                        act.outfit = o;
                        o
                    }
                };
                if let Some(o) = mo {
                    if o.is_loaded() {
                        if let Some(ped) = g.ped_from_handle(act.swapped_handle) {
                            match o.apply_now(&ped) {
                                Ok(true) => {
                                    act.outfit_applied = true;
                                    viper::dlog!(
                                        "model-replacement: protagonist-swap applied default outfit for {}",
                                        ped_model_label(act.target_model)
                                    );
                                }
                                Ok(false) => {}
                                Err(_) => {
                                    act.outfit_applied = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Enforce selected voice mode (Keep Protagonist Voice vs Target Character Voice).
        self.tick_voice(g);
    }

    fn tick_voice(&mut self, g: &Game<'_>) {
        let Some(act) = &mut self.active else { return };
        if act.voice_applied == Some(self.voice_mode) || act.voice_retries >= VOICE_MAX_RETRIES {
            return;
        }
        if viper_rt::engine::gun::world_busy() {
            return;
        }
        let Some(ped) = g.ped_from_handle(act.swapped_handle) else {
            return;
        };
        let ptr = ped.entity().address();

        // Capture the target ped's own native voice before overriding it.
        if act.target_voice.is_none() {
            act.target_voice = voice::read_voice_hash(ptr);
        }
        // Also retry reading the original lead's voice hash if audio initialized lazily.
        if act.protagonist_voice.is_none() {
            if let Some(orig) = g.ped_from_handle(act.original_handle) {
                act.protagonist_voice = voice::read_voice_hash(orig.entity().address());
            }
        }

        act.voice_retries = act.voice_retries.saturating_add(1);
        match self.voice_mode {
            VoiceMode::Protagonist => {
                let Some(lead_voice) = act.protagonist_voice else {
                    act.voice_applied = Some(VoiceMode::Protagonist);
                    return;
                };
                if voice::read_voice_hash(ptr) == Some(lead_voice)
                    || voice::apply_voice_hash(ptr, lead_voice)
                {
                    act.voice_applied = Some(VoiceMode::Protagonist);
                    viper::log!(
                        "model-replacement: protagonist-swap voice -> Keep Protagonist (0x{lead_voice:08X})"
                    );
                }
            }
            VoiceMode::Target => {
                if let Some(tgt_voice) = act.target_voice {
                    if voice::read_voice_hash(ptr) == Some(tgt_voice)
                        || voice::apply_voice_hash(ptr, tgt_voice)
                    {
                        act.voice_applied = Some(VoiceMode::Target);
                        viper::log!(
                            "model-replacement: protagonist-swap voice -> Target Character (0x{tgt_voice:08X})"
                        );
                    }
                } else if act.voice_retries >= 10 {
                    // Cutscene-only ped with no native voice bank: leave as-is cleanly.
                    act.voice_applied = Some(VoiceMode::Target);
                    viper::log!(
                        "model-replacement: protagonist-swap voice -> Target Character (model has no ambient voice bank)"
                    );
                }
            }
        }
    }

    fn try_apply_now(&mut self, g: &Game<'_>) {
        let now = g.now_ms();
        let Some(target_model) = self.desired else { return };
        if viper_rt::engine::gun::world_busy() || g.cutscene_active() {
            self.retry_after_ms = now + RETRY_DELAY_MS;
            return;
        }
        let Ok(me) = g.player() else {
            self.retry_after_ms = now + RETRY_DELAY_MS;
            return;
        };
        if me.vehicle().ok().flatten().is_some() {
            self.retry_after_ms = now + RETRY_DELAY_MS;
            return;
        }
        let (Ok(pos), Ok(heading), Ok(cur_handle), Ok(cur_model)) =
            (me.position(), me.heading(), me.entity().handle(), me.model())
        else {
            self.retry_after_ms = now + RETRY_DELAY_MS;
            return;
        };

        // If the user picked the exact vanilla lead we originally started from, cleanly revert!
        if let Some(act) = &self.active {
            if target_model == act.original_model {
                let _ = self.restore_to_original(g, "selected own lead");
                self.desired = None;
                return;
            }
        } else if cur_model == target_model {
            // Already playing as this vanilla model (e.g. Jason while Jason).
            return;
        }

        // Snapshot current weapons, ammo, clips, health, armor, and voice before switching.
        let loadout = LoadoutSnapshot::capture(&me);
        let cur_ptr = me.entity().address();
        let cur_voice = voice::read_voice_hash(cur_ptr);
        let cur_ragdoll = me.can_ragdoll().unwrap_or(true);

        // Spawn the target character beside the player so collision never intersects.
        let side = pos
            + viper_rt::math::forward(heading + core::f32::consts::FRAC_PI_2) * SPAWN_SIDE_OFFSET;
        let new_ped = match g.spawn_ped(target_model, side, heading) {
            Ok(p) => p,
            Err(Error::ModelStreaming) => {
                self.retry_after_ms = now + RETRY_DELAY_MS;
                return;
            }
            Err(e) => {
                viper::log!(
                    "model-replacement: protagonist-swap spawn {} failed: {e}",
                    ped_model_label(target_model)
                );
                let _ = g.notify(&TR.f(
                    "notify.protagonist_failed",
                    &[("model", &ped_model_label(target_model)), ("error", &e.localized())],
                ));
                self.desired = None;
                return;
            }
        };

        let Ok(new_handle) = new_ped.entity().handle() else {
            let _ = new_ped.entity().delete();
            self.retry_after_ms = now + RETRY_DELAY_MS;
            return;
        };

        if let Err(e) = g.switch_player_to(&new_ped) {
            let _ = new_ped.entity().delete();
            viper::log!(
                "model-replacement: protagonist-swap switch_player_to {} failed: {e}",
                ped_model_label(target_model)
            );
            self.retry_after_ms = now + RETRY_DELAY_MS;
            return;
        }

        // Move the new player ped cleanly into the exact spot the player was standing.
        let _ = new_ped.teleport(pos);
        let _ = new_ped.set_heading(heading);

        // Either preserve the original Jason/Lucia ped (first swap) or delete the previous swapped
        // ped while keeping the original Jason/Lucia ped intact (re-swap).
        let (orig_handle, orig_model, orig_ragdoll, orig_proofs, lead_voice) =
            if let Some(prev) = self.active.take() {
                if let Some(old_swap) = g.ped_from_handle(prev.swapped_handle) {
                    if old_swap.entity().handle().ok() != Some(new_handle) {
                        let _ = old_swap.entity().delete();
                    }
                }
                (
                    prev.original_handle,
                    prev.original_model,
                    prev.original_was_ragdoll,
                    prev.original_proofs,
                    prev.protagonist_voice.or(cur_voice),
                )
            } else {
                // First swap from vanilla Jason/Lucia: protect and hide the original ped.
                let mut proofs = [false; DamageType::COUNT];
                if let Some(orig) = g.ped_from_handle(cur_handle) {
                    for dt in DamageType::all() {
                        proofs[dt.index() as usize] = orig.is_proof(dt).unwrap_or(false);
                        let _ = orig.set_proof(dt, true);
                    }
                    let _ = orig.teleport(side);
                    let _ = orig.set_alpha(0);
                    let _ = orig.set_can_ragdoll(false);
                    let _ = orig.stand_still(None);
                }
                (cur_handle, cur_model, cur_ragdoll, proofs, cur_voice)
            };

        // Transfer vitals, armor, combat readiness, and weapons immediately + defer clip/draw sync.
        loadout.apply_immediate(&new_ped);
        self.pending_loadout = Some(PendingLoadoutSync::new(new_handle, loadout, now));

        let target_voice = voice::read_voice_hash(new_ped.entity().address());
        let outfit = ModelOutfit::default_for(g, target_model).ok();

        self.active = Some(ActiveSwap {
            target_model,
            swapped_handle: new_handle,
            original_handle: orig_handle,
            original_model: orig_model,
            original_was_ragdoll: orig_ragdoll,
            original_proofs: orig_proofs,
            protagonist_voice: lead_voice,
            target_voice,
            voice_applied: None,
            voice_retries: 0,
            outfit,
            outfit_applied: false,
        });

        self.tick_voice(g);

        viper::log!(
            "model-replacement: protagonist-swap active -> {} (hash=0x{:016X}, orig=0x{:016X}, voice={} lead_v={:?} tgt_v={:?})",
            ped_model_label(target_model),
            target_model.hash(),
            orig_model.hash(),
            self.voice_mode.as_str(),
            lead_voice.map(|v| format!("0x{v:08X}")),
            target_voice.map(|v| format!("0x{v:08X}")),
        );
    }

    fn unprotect_original(&self, g: &Game<'_>, act: &ActiveSwap) {
        if let Some(orig) = g.ped_from_handle(act.original_handle) {
            let _ = orig.reset_alpha();
            for dt in DamageType::all() {
                let _ = orig.set_proof(dt, act.original_proofs[dt.index() as usize]);
            }
            let _ = orig.set_can_ragdoll(act.original_was_ragdoll);
            let _ = orig.clear_tasks();
        }
    }

    fn restore_to_original(&mut self, g: &Game<'_>, why: &str) -> bool {
        let Some(act) = self.active.take() else {
            return false;
        };
        let now = g.now_ms();
        let cur = g.player().ok();
        let loadout = cur.as_ref().map(|p| LoadoutSnapshot::capture(p));
        let pos_hdg = cur
            .as_ref()
            .and_then(|p| Some((p.position().ok()?, p.heading().ok()?)));

        let mut restored_handle: Option<ScriptHandle> = None;

        // Primary path: switch straight back to the preserved original Jason/Lucia ped.
        if let Some(orig) = g.ped_from_handle(act.original_handle) {
            self.unprotect_original(g, &act);
            if g.switch_player_to(&orig).is_ok() {
                if let Some((pos, heading)) = pos_hdg {
                    let _ = orig.teleport(pos);
                    let _ = orig.set_heading(heading);
                }
                if let Some(snap) = &loadout {
                    snap.apply_immediate(&orig);
                    self.pending_loadout =
                        Some(PendingLoadoutSync::new(act.original_handle, snap.clone(), now));
                }
                restored_handle = Some(act.original_handle);
            }
        }

        // Bulletproof fallback: if the original ped was culled (e.g. player drove across Leonida),
        // spawn a fresh native ped of the original lead (Jason/Lucia) so revert NEVER fails.
        if restored_handle.is_none() {
            let fallback_model = if is_vanilla_lead(act.original_model) {
                act.original_model
            } else {
                self.last_lead_model.unwrap_or(JASON)
            };
            if let Some((pos, heading)) = pos_hdg {
                let side = pos
                    + viper_rt::math::forward(heading + core::f32::consts::FRAC_PI_2)
                        * SPAWN_SIDE_OFFSET;
                if let Ok(fresh) = g.spawn_ped(fallback_model, side, heading) {
                    if g.switch_player_to(&fresh).is_ok() {
                        let _ = fresh.teleport(pos);
                        let _ = fresh.set_heading(heading);
                        if let Some(snap) = &loadout {
                            snap.apply_immediate(&fresh);
                            if let Ok(fh) = fresh.entity().handle() {
                                self.pending_loadout =
                                    Some(PendingLoadoutSync::new(fh, snap.clone(), now));
                                restored_handle = Some(fh);
                            }
                        }
                    } else {
                        let _ = fresh.entity().delete();
                    }
                }
            }
        }

        // Remove the temporary swapped ped once the player has switched off it.
        if let Some(swapped) = g.ped_from_handle(act.swapped_handle) {
            if Some(act.swapped_handle) != restored_handle {
                let _ = swapped.entity().delete();
            }
        }

        viper::log!(
            "model-replacement: protagonist-swap reverted ({why}, ok={})",
            restored_handle.is_some()
        );
        restored_handle.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_mode_round_trips_and_toggles() {
        assert_eq!(VoiceMode::parse("protagonist"), VoiceMode::Protagonist);
        assert_eq!(VoiceMode::parse("PROTAGONIST"), VoiceMode::Protagonist);
        assert_eq!(VoiceMode::parse("target"), VoiceMode::Target);
        assert_eq!(VoiceMode::parse("character"), VoiceMode::Target);
        assert_eq!(VoiceMode::parse("npc"), VoiceMode::Target);
        assert_eq!(VoiceMode::parse(""), VoiceMode::Protagonist);
        assert_eq!(VoiceMode::Protagonist.toggle(), VoiceMode::Target);
        assert_eq!(VoiceMode::Target.toggle(), VoiceMode::Protagonist);
        assert_eq!(VoiceMode::Protagonist.as_str(), "protagonist");
        assert_eq!(VoiceMode::Target.as_str(), "target");
    }

    #[test]
    fn story_roster_covers_full_cast_with_featured_first() {
        let roster = story_roster(&[]);
        assert!(
            roster.len() >= 350,
            "expected full story cast (>=350), got {}",
            roster.len()
        );
        // Featured story leads must appear first in exact order.
        for (i, &expected_hash) in FEATURED_STORY.iter().enumerate() {
            assert_eq!(
                roster[i].1.hash(),
                expected_hash,
                "featured index {i} mismatch"
            );
        }
        // No duplicates anywhere in the roster.
        let mut hashes: Vec<u64> = roster.iter().map(|(_, m)| m.hash()).collect();
        hashes.sort_unstable();
        hashes.dedup();
        assert_eq!(hashes.len(), roster.len(), "story roster must not contain duplicates");
        // Remaining story characters after featured are sorted case-insensitively.
        let tail = &roster[FEATURED_STORY.len()..];
        assert!(
            tail.windows(2)
                .all(|w| w[0].0.to_ascii_lowercase() <= w[1].0.to_ascii_lowercase()),
            "story roster tail must be alphabetically sorted"
        );
    }

    #[test]
    fn story_roster_filters_by_live_models() {
        let live = [
            Model::from_hash(0x1AC3_3233_2A7E_7C3F), // Boobie Ike
            Model::from_hash(0x0520_920F_DF95_1443), // Raul
            JASON,                                   // main char (kind 7), not in story kind 13
        ];
        let roster = story_roster(&live);
        assert_eq!(roster.len(), 2);
        assert_eq!(roster[0].1.hash(), 0x1AC3_3233_2A7E_7C3F);
        assert_eq!(roster[1].1.hash(), 0x0520_920F_DF95_1443);
    }

    #[test]
    fn vanilla_lead_detection() {
        assert!(is_vanilla_lead(JASON));
        assert!(is_vanilla_lead(LUCIA));
        assert!(!is_vanilla_lead(Model::from_hash(0x1AC3_3233_2A7E_7C3F)));
    }
}
