# DDRM source provenance

`python -m evaluation.setup_ddrm` clones https://github.com/bahjat-kawar/ddrm at revision
`32b6b3ccfda532ba01c9cc5b6e7456c3a06a6ca2`. The upstream MIT license remains in
`ddrm/LICENSE`. The generated checkout is excluded from version control.

The only source patch changes `xs[-1].to('cuda')` to `xs[-1].to(x.device)` in
`functions/denoising.py`, allowing small CPU integration tests and respecting
the caller's device. The sampling equations are unchanged.

The optional pretrained checkpoint comes from the OpenAI URL used by upstream:
https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt

The setup script records the URL, revision, size and locally computed SHA-256
alongside the checkpoint. This hash records the downloaded artifact; it is not
an independently authenticated publisher signature.
