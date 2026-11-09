# OHOS Vulkan surface patch

Base: the crates.io `wgpu-hal` 30.0.1 package, from gfx-rs/wgpu.
The upstream MIT and Apache-2.0 license texts are retained in this directory.

Upstream source commit: `40f4a34ebaf56f9a046231f54125ad046239d3f3`.
Published package SHA-256: `b6b7fb58561a792bc237628ba0792e332de418fefe145f13b5ed8201e6d52f58`.

Only `src/vulkan/instance.rs` is changed and `src/vulkan/ohos.rs` is added:

- Enable `VK_OHOS_surface` on OHOS; exclude desktop X11/Wayland WSI requests.
- Resolve `vkCreateSurfaceOHOS` through the instance, with the native SDK ABI.
- Map `OhosNdk` window handles to an owned Vulkan surface through the existing
  HAL surface wrapper, preserving its normal swapchain and destruction logic.
- Propagate missing entry points, driver errors, and null handles as errors.

The ABI is from the HarmonyOS SDK `vulkan/vulkan_ohos.h`, with structure type
1000685000 defined in `vulkan_core.h`. Tests exercise the descriptor ABI and
error handling without a GPU. This patch does not change ash's version.

Consumers must select this package with a workspace-root `[patch.crates-io]`
override. Cargo ignores patches declared by dependency manifests. The miniquad
manifest includes the same override for standalone fork development.

CPU-only regression tests:

```sh
cargo test --manifest-path vendor/wgpu-hal/Cargo.toml --no-default-features --features vulkan --lib vulkan::instance::ohos::tests
```

The 64-bit C layout has also been checked with `_Static_assert` against the
installed OHOS SDK headers (size 32; offsets 0, 8, 16, 24).
