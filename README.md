# Model Replacement

Replace any character, NPC or vehicle in GTA VI (F8 menu): swap in-game models (Jason, Lucia,
Mandy, Vickie or any ped/vehicle) with forced outfits, put on a look saved with the Appearance
Menu mod, copy the nearest NPC, and save it to load next time. It replaces the old Character
Swap mod and reads its saved settings.

A [VIper](https://github.com/viper-community/viper) mod. Install it from the mod store in the
VIper launcher.

## Building

```sh
rustup target add x86_64-pc-windows-msvc
cargo build --release --locked
```

The DLL is `target/x86_64-pc-windows-msvc/release/viper_model_replacement.dll`.

## Releasing

Bump `version` in `Cargo.toml`, add a `## v<version>` section to `CHANGELOG.md`, and merge the
change into `main` through a pull request. GitHub Actions builds and attests the DLL, and the
VIper marketplace publishes it after its checks. See
[docs/mod-repos.md](https://github.com/viper-community/viper/blob/main/docs/mod-repos.md).

Don't edit `.github/` or `CODEOWNERS`: they come from the VIper template.

## License

LGPL-2.1-or-later. See `LICENSE`.
