# CUDASTAB

Find large biomes at (0, 0) in Minecraft Java Edition, but with CUDA.

# Preface

I should say that this program is quite hard to compile and use. CUDASTAB is simply a project I did during a weekend because of wanting to try CUDA in Rust and seeing the inefficiencies of the predecessor project [STABBING](https://github.com/ImAchievers/STABBING). Frankly, the code can be described as _human slop_ (it does not generalize to my coding skills though, I have been writing code for 6+ years and the only reason why this code is trash is because I didn't want to spend too much efforts on this dumb project).

If you want to learn anything, you should probably read [rustbiomes](https://github.com/ALaggyDev/rustbiomes) instead - that _is_ a project I actually care about (a lot of the code here are copied directly from rustbiomes). I can't be bothered to maintain CUDASTAB (sorry).

# How to run

I don't expect anyone other than me can actually get this code running, due to the experimental support of CUDA in Rust. Basically the gist is:

1. Download rustup
2. Depending on your OS, download [cuda-rust](https://github.com/NVIDIA/cuda-rust) or [cuda-rust-windows](https://github.com/ansidium/cuda-rust-windows).
3. Modify `Cargo.toml` to use your local `cuda-rust` packge version.
4. Run `cargo oxide run`

Modify `src/main.rs` to change the parameters of the search, or modify `src/rustbiomes/rtree/mod.rs` to change the MC version.

# How it works

Basically there's two CUDA kernels:

-   Kernel A: Efficiently computes the (0, 0) biome for each seed, then filters for the biomes we want.
-   Kernel B: Trace the outer edges of the biome to compute the upper maximum size of the biome.
-   CPU: If the biome is large enough, we do an actual flood fill on the CPU.

# Closing

Do whatever you want with this code. Find optimizations in this, rewrite this in C, throw it into AI to optimize, whatever I don't care.
