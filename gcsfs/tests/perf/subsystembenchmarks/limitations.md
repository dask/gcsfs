# Known Accelerator and Framework Limitations

Accelerator and framework combinations these benchmarks do not support, each
with a minimal standalone repro and error output. Launchers must not schedule
them.

<a id="lightning-tpu"></a>
## lightning-tpu

- **Group:** `checkpointing/pytorch_lightning`
- **Accelerator:** `tpu` (TorchTPU)
- **Status:** Not supported (Lightning does not support TorchTPU).

PyTorch Lightning does not support the TorchTPU (`torch_tpu`) backend:

1. `Trainer(accelerator="tpu")` requires `torch_xla` rather than TorchTPU, and
   `SingleDeviceStrategy`/`DDPStrategy` do not recognize `torch.device("tpu")`.
2. `FSDPStrategy` explicitly rejects non-CUDA accelerators (requiring
   `CUDAAccelerator`).
3. Lightning's launcher/signal setup resets `libtpu`'s `SIGPROF` handler,
   causing runtime failures under TorchTPU.

Minimal repro (Lightning 2.6.6, without `torch_xla`):

```bash
python -c 'import lightning.pytorch as pl; pl.Trainer(accelerator="tpu")'
# ModuleNotFoundError: Requirement 'torch_xla>=1.13' not met. HINT: Try running `pip install -U 'torch_xla>=1.13'`

python -c 'import lightning.pytorch as pl; pl.Trainer(accelerator="cpu", strategy="fsdp")'
# ValueError: The strategy `fsdp` requires a GPU accelerator, but received `accelerator='cpu'`. Please set `accelerator='cuda'`, `accelerator='gpu'`, or pass a `CUDAAccelerator()` instance to use FSDP.
```

Because Lightning only targets `torch_xla` for TPUs (which is outside the
TorchTPU stack used by these benchmarks), `checkpointing/pytorch_lightning`
does not run on TPU.

<a id="ray-sharded-torch-tpu-0.2"></a>
## ray-sharded-torch-tpu-0.2

- **Group:** `checkpointing/ray_pytorch` (`fsdp_*` and `model_parallel_*` strategies)
- **Accelerator:** `tpu` (TorchTPU)
- **Status:** Needs `torch_tpu>=0.3.0`. The GKE image (`torch-tpu:0.3.0-rc1`)
  ships 0.3.0, and `pip install torch_tpu` resolves to 0.3.0. These cases fail on
  `torch_tpu==0.2.0`.

These strategies load the Hugging Face model on CPU and let FSDP2 `fully_shard`
move each rank's shard to the TPU (`tensor.data = tensor.to(device)`).
`torch_tpu==0.2.0` rejects that CPU-to-TPU `.data` swap. `single`/`ddp` move the
whole model first, and `checkpointing/pytorch_{save,load,reshard}` build the model
on the meta device, so those cases are unaffected.

Minimal repro (TPU host, `torch_tpu==0.2.0`):

```bash
python -c 'import torch; p = torch.nn.Parameter(torch.zeros(2)); p.data = p.to("tpu")'
# RuntimeError: Attempted to call `variable.set_data(tensor)`, but `variable` and `tensor` have incompatible tensor type.
```
