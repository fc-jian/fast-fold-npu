# Credits and third-party terms

[MIT](LICENSE) covers the original Fast Fold NPU work. A copy of that license is also installed in the image. Upstream projects, data and parameters retain their own terms.

## Special thanks to cf-cuda

Thank you to **Sergey Ovchinnikov** for [colabfold-cuda (cf-cuda)](https://github.com/sokrypton/colabfold-cuda). Its inference design inspired the use of batched samples, static projections, fused pair operations, launch conventions and work accounting in this port. The scheduling and launcher adaptations retain the [upstream BEER-WARE notice](licenses/colabfold-cuda.txt). The [fast-fold-ascend-ops submodule](third_party/fast-fold-ascend-ops) supplies the Ascend C kernels under its own MIT license. PyTorch and CANN supply the matrix and attention primitives. The original CUDA binary used for benchmarking remains an external dependency. No CUDA binaries, relaxation code, featurizer headers, model parameters or upstream job fixtures are bundled here.

## Models

- **Based on OpenDDE by Aureka**. [OpenDDE](https://huggingface.co/aurekaresearch/OpenDDE) provides the OpenDDE v2 release. See the [OpenDDE v2 Community License](licenses/OpenDDE-v2.md) for applicable terms, including attribution, redistribution and external services. The port changes the runtime, input handling and inference implementation. It uses an unchanged base checkpoint.
- [Protenix](https://github.com/bytedance/Protenix) provides the v2 framework. Its [Apache 2.0 source license](licenses/Apache-2.0.txt) and the **separate proprietary v2 model terms** cover different materials. No v2 parameters are distributed.
- [Mol-1](https://github.com/molence/Mol-1) supplies the base model implementation and common chemical data archive. See [Apache 2.0](licenses/Apache-2.0.txt) and [the project's third-party notices](licenses/Mol-1-NOTICES.md).

The [builder](build/prepare.py) fetches versioned upstream sources independently. The [framework adapter](build/adapt.py) and [Protenix adapter](build/ptlib.py) modify staged copies for offline operation, device selection, data handling and inference. Preserve the embedded copyright, license and modification notices. See [checkpoint installation](docs/weights.md) for separate access instructions.

## Runtime and examples

- The SIF uses [PyTorch](https://github.com/pytorch/pytorch) and [torch_npu](https://github.com/Ascend/pytorch). The build defers an inactive HIP import in the packaged PyTorch copy. For optimized inference it also compiles an alternative import index for four pinned torch_npu modules. The [build transformation](build/eager.py) omits training and compiler registrations and defers two backward helpers. The wheel sources and their original import index remain in the image. Use `--disable eager-init` for the standard torch_npu initialization path. The host provides the Ascend driver, CANN and Apptainer.
- [Kalign 3.3.5](https://packages.debian.org/bookworm/kalign) runs as a separate command for templates. Its unmodified Debian ARM64 executable, GPL text, copyright notice, upstream source, Debian patches and source package description ship together. Look in `/usr/share/doc/kalign` for the source and notices.
- The example protein sequence is based on [PDB 1UBQ](https://www.rcsb.org/structure/1UBQ) by Vijay-Kumar, Bugg and Cook. Small synthetic alignments and mixed inputs exercise file handling. See the [wwPDB Chemical Component Dictionary](https://www.wwpdb.org/data/ccd) for chemical definitions. The benchmark tables contain derived measurements. Structures, real alignments and model outputs stay outside this repository.
- The reported interface scores were computed with [DockQ](https://github.com/bjornwallner/DockQ) 2.1.3. The package is external.

Before redistributing any built SIF, review its complete dependency inventory, including the exact openEuler RPMs and Python wheels, and provide any required licenses, notices and corresponding source. The [v0.5.0 package and runtime sources](docs/registry.md) include the system inventory and corresponding source archives for that release. The development image has a different runtime inventory.
