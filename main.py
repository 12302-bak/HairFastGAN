import argparse
import copy
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import torch
from torchvision.utils import save_image
from tqdm.auto import tqdm

from hair_swap import HairFast, get_parser
from utils.image_utils import list_image_files


def _run_experiments(model_args, args, experiments, folder_mode, worker_id=None):
    load_start = time.perf_counter()
    hair_fast = HairFast(model_args)
    tag = f'[main][{model_args.device}]' if worker_id is not None else '[main]'
    print(f'{tag} models loaded once in {time.perf_counter() - load_start:.2f}s', flush=True)

    iterator = tqdm(experiments) if worker_id is None else experiments
    for exp_index, exp in enumerate(iterator, 1):
        if isinstance(exp, str):
            file_1, file_2, file_3 = exp.split()
        else:
            file_1, file_2, file_3 = exp

        face_path = args.input_dir / file_1
        shape_path = args.input_dir / file_2
        color_path = args.input_dir / file_3

        base_name = '_'.join([path.stem for path in (face_path, shape_path, color_path)])
        exp_name = base_name if model_args.save_all else None

        if worker_id is not None:
            print(f'{tag} [{exp_index}/{len(experiments)}] '
                  f'{face_path.name} + {shape_path.name} + {color_path.name}', flush=True)

        if folder_mode:
            output_dir = args.output_dir / 'face'
            os.makedirs(output_dir, exist_ok=True)
            output_image_path = output_dir / f'{base_name}.png'
        elif isinstance(exp, str) or args.result_path is None:
            os.makedirs(args.output_dir, exist_ok=True)
            output_image_path = args.output_dir / f'{base_name}.png'
        else:
            os.makedirs(args.result_path.parent, exist_ok=True)
            output_image_path = args.result_path

        final_image = hair_fast.swap(face_path, shape_path, color_path,
                                     benchmark=args.benchmark, exp_name=exp_name)
        save_image(final_image, output_image_path)


def _parallel_devices(device, num_experiments):
    device = str(device)
    if device != 'cuda' or not torch.cuda.is_available() or num_experiments < 2:
        return []
    gpu_count = torch.cuda.device_count()
    if gpu_count < 2:
        return []
    return [f'cuda:{i}' for i in range(min(gpu_count, num_experiments))]


def _split_experiments(experiments, num_chunks):
    n = len(experiments)
    return [experiments[i * n // num_chunks:(i + 1) * n // num_chunks] for i in range(num_chunks)]


def _precompile_cuda_ops():
    try:
        from models.stylegan2.op.fused_act import _get_fused
        from models.stylegan2.op.upfirdn2d import _get_upfirdn2d_op
        if _get_fused() is None or _get_upfirdn2d_op() is None:
            os.environ['HAIRFAST_DISABLE_CUDA_OPS'] = '1'
    except Exception:
        os.environ['HAIRFAST_DISABLE_CUDA_OPS'] = '1'


def _worker_entry(model_args, args, experiments, folder_mode, device, worker_id):
    if torch.cuda.is_available():
        torch.cuda.set_device(torch.device(device))
    worker_model_args = copy.copy(model_args)
    worker_model_args.device = device
    _run_experiments(worker_model_args, args, experiments, folder_mode, worker_id=worker_id)


def main(model_args, args):
    experiments: list[str | tuple[str | Path, str | Path, str | Path]] = []
    folder_mode = False
    if args.file_path is not None:
        with open(args.file_path, 'r') as file:
            experiments.extend(file.readlines())

    if all(path is not None for path in (args.face_path, args.shape_path, args.color_path)):
        experiments.append((args.face_path, args.shape_path, args.color_path))

    # If no explicit experiment was provided and input_dir contains face/shape/color folders,
    # run face x shape x color combinations and save them under output_dir/face/.
    if not experiments:
        face_dir, shape_dir, color_dir = (args.input_dir / name for name in ('face', 'shape', 'color'))
        if face_dir.is_dir() and shape_dir.is_dir() and color_dir.is_dir():
            face_files = list_image_files(face_dir)
            shape_files = list_image_files(shape_dir)
            color_files = list_image_files(color_dir)
            if not face_files or not shape_files or not color_files:
                raise ValueError(
                    f'Folder mode requires images in {face_dir}, {shape_dir} and {color_dir}')
            experiments = [
                (Path('face') / face_file, Path('shape') / shape_file, Path('color') / color_file)
                for face_file in face_files
                for shape_file in shape_files
                for color_file in color_files
            ]
            folder_mode = True
            print(
                f'[main] folder mode: {len(face_files)} face x {len(shape_files)} shape x '
                f'{len(color_files)} color = {len(experiments)} experiments -> {args.output_dir / "face"}',
                flush=True,
            )

    if not experiments:
        available = sorted(p.name for p in args.input_dir.iterdir()) if args.input_dir.is_dir() else []
        raise FileNotFoundError(
            'No inference inputs found. Provide --face_path/--shape_path/--color_path, --file_path, '
            f'or create {args.input_dir}/face, {args.input_dir}/shape, {args.input_dir}/color with images. '
            f'Available entries in {args.input_dir}: {available}'
        )

    devices = _parallel_devices(model_args.device, len(experiments))
    if devices:
        print(f'[main] parallel mode: {len(experiments)} experiments across {len(devices)} GPUs '
              f'({", ".join(devices)})', flush=True)
        _precompile_cuda_ops()
        chunks = _split_experiments(experiments, len(devices))
        ctx = mp.get_context('spawn')
        processes = []
        for worker_id, (device, chunk) in enumerate(zip(devices, chunks)):
            proc = ctx.Process(
                target=_worker_entry,
                args=(model_args, args, chunk, folder_mode, device, worker_id),
            )
            proc.start()
            processes.append((device, proc))
        failed = []
        for device, proc in processes:
            proc.join()
            if proc.exitcode != 0:
                failed.append((device, proc.exitcode))
        if failed:
            raise RuntimeError(f'Some GPU workers failed: {failed}')
    else:
        _run_experiments(model_args, args, experiments, folder_mode)


if __name__ == "__main__":
    model_parser = get_parser()
    parser = argparse.ArgumentParser(description='HairFast evaluate')
    parser.add_argument('--input_dir', type=Path, default='', help='The directory of the images to be inverted')
    parser.add_argument('--benchmark', action='store_true', help='Calculates the speed of the method during the session')

    # Arguments for a set of experiments
    parser.add_argument('--file_path', type=Path, default=None,
                        help='File with experiments with the format "face_path.png shape_path.png color_path.png"')
    parser.add_argument('--output_dir', type=Path, default=Path('output'), help='The directory for final results')

    # Arguments for single experiment
    parser.add_argument('--face_path', type=Path, default=None, help='Path to the face image')
    parser.add_argument('--shape_path', type=Path, default=None, help='Path to the shape image')
    parser.add_argument('--color_path', type=Path, default=None, help='Path to the color image')
    parser.add_argument('--result_path', type=Path, default=None, help='Path to save the result')

    args, unknown1 = parser.parse_known_args()
    model_args, unknown2 = model_parser.parse_known_args()

    unknown_args = set(unknown1) & set(unknown2)
    if unknown_args:
        file_ = sys.stderr
        print(f"Unknown arguments: {unknown_args}", file=file_)

        print("\nExpected arguments for the model:", file=file_)
        model_parser.print_help(file=file_)

        print("\nExpected arguments for evaluate:", file=file_)
        parser.print_help(file=file_)

        sys.exit(1)

    main(model_args, args)
