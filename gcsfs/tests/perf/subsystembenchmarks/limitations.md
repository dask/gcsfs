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
