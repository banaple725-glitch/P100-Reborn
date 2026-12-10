#!/usr/bin/env python3
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile

import numpy as np
from gguf import GGMLQuantizationType, GGUFEndian, GGUFReader, GGUFValueType, LlamaFileType


F16, BF16, F32 = (GGMLQuantizationType.F16, GGMLQuantizationType.BF16, GGMLQuantizationType.F32)
FLOAT_BYTES = {F16: 2, BF16: 2, F32: 4}
SENSITIVE = re.compile(r'(^|\.)(hc_[^.]*|ssm_(alpha|beta)([^.]*)?|ple_conv1d)(\.|$)')
CHUNK = 4 * 1024 * 1024


class HeaderReader(GGUFReader):
    def _build_tensors(self, start_offs, fields):
        self.tensor_fields = fields


@dataclass
class Tensor:
    name: str
    shape: tuple
    dtype: GGMLQuantizationType
    count: int
    offset: int
    header_pos: int

    @property
    def size(self):
        return self.count * FLOAT_BYTES[self.dtype]


def describe(reader):
    if reader.endianess != GGUFEndian.LITTLE:
        raise ValueError('expected a little-endian GGUF')
    if (reader.get_field('split.count') and reader.get_field('split.count').contents() != 1):
        raise ValueError('expected a standalone GGUF; merge split files first')
    tensors = []
    for field in reader.tensor_fields:
        fields = field.parts
        shape = tuple(int(dim) for dim in fields[3])
        dtype = GGMLQuantizationType(fields[4][0])
        if dtype not in FLOAT_BYTES or not shape or min(shape) <= 0:
            raise ValueError(f'unsupported tensor {field.name}: {dtype.name} {shape}')
        offset = reader.data_offset + int(fields[5][0])
        header_pos = field.offset + sum(int(part.nbytes) for part in fields[:4])
        tensors.append(Tensor(field.name, shape, dtype, math.prod(shape), offset, header_pos))
    if len({tensor.name for tensor in tensors}) != len(tensors):
        raise ValueError('duplicate tensor name')
    last_end = reader.data_offset
    for tensor in sorted(tensors, key=lambda item: item.offset):
        if tensor.offset < last_end or (tensor.offset - reader.data_offset) % reader.alignment:
            raise ValueError(f'invalid tensor offset for {tensor.name}')
        last_end = tensor.offset + tensor.size
    return tensors, last_end


def floats(data, tensor, first, count):
    if tensor.dtype == BF16:
        bits = np.frombuffer(data, '<u2', count, tensor.offset + 2 * first)
        return (bits.astype('<u4') << 16).view('<f4')
    return np.frombuffer(data, '<f4' if tensor.dtype == F32 else '<f2', count,
                         tensor.offset + FLOAT_BYTES[tensor.dtype] * first)


def convert(source, output, stable):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    reader = HeaderReader(source)
    tensors, minimum_size = describe(reader)
    if reader.data.nbytes < minimum_size:
        raise ValueError('GGUF body is incomplete')
    ftype = reader.get_field('general.file_type')
    if ftype is None or ftype.types != [GGUFValueType.UINT32]:
        raise ValueError('expected uint32 general.file_type')
    required = reader.data_offset + sum(
        (tensor.count * (4 if tensor.dtype == BF16 else FLOAT_BYTES[tensor.dtype]) + reader.alignment - 1)
        // reader.alignment * reader.alignment for tensor in tensors
    )
    if shutil.disk_usage(output.parent).free < required:
        raise OSError(f'insufficient free space for worst-case output ({required} bytes)')

    header = bytearray(reader.data[:reader.data_offset])
    ftype_pos = ftype.offset + sum(int(part.nbytes) for part in ftype.parts[:-1])
    struct.pack_into('<I', header, ftype_pos, int(LlamaFileType.MOSTLY_F16))
    audits = []
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + '.', suffix='.part', delete=False) as file:
            temp_name = Path(file.name)
            file.write(header)
            for tensor in sorted(tensors, key=lambda item: item.offset):
                offset = file.tell() - reader.data_offset
                padding = -offset % reader.alignment
                file.write(b'\0' * padding)
                offset += padding
                dtype = tensor.dtype
                if dtype == BF16:
                    dtype = F32 if stable and SENSITIVE.search(tensor.name) else F16

                low, high = math.inf, -math.inf
                zeroed = subnormal = overflow = 0
                for begin in range(0, tensor.count, CHUNK):
                    count = min(CHUNK, tensor.count - begin)
                    array = floats(reader.data, tensor, begin, count)
                    if not np.isfinite(array).all():
                        raise ValueError(f'NaN or Inf in source tensor {tensor.name} at element {begin}')
                    low, high = min(low, float(array.min())), max(high, float(array.max()))
                    if tensor.dtype == BF16:
                        overflow += int(np.count_nonzero(np.abs(array) > np.finfo(np.float16).max))
                    if tensor.dtype == BF16 and dtype == F16 and not overflow:
                        with np.errstate(under='ignore'):
                            half = array.astype('<f2')
                        zeroed += int(np.count_nonzero((half == 0) & (array != 0)))
                        subnormal += int(np.count_nonzero((half != 0) & (np.abs(half) < np.finfo(np.float16).tiny)))
                        file.write(memoryview(half).cast('B'))
                    elif dtype != F16 or tensor.dtype == F16:
                        file.write(memoryview(array).cast('B'))

                if dtype == F16 and overflow:
                    dtype = F32
                    zeroed = subnormal = 0
                    file.seek(reader.data_offset + offset)
                    for begin in range(0, tensor.count, CHUNK):
                        array = floats(reader.data, tensor, begin, min(CHUNK, tensor.count - begin))
                        file.write(memoryview(array).cast('B'))
                struct.pack_into('<IQ', header, tensor.header_pos, int(dtype), offset)
                audits.append({'name': tensor.name, 'shape': tensor.shape, 'source': tensor.dtype.name,
                               'target': dtype.name, 'min': low, 'max': high, 'fp16_out_of_range': overflow,
                               'fp16_rounded_to_zero': zeroed, 'fp16_subnormal': subnormal})
            file.seek(0)
            file.write(header)
            file.flush()
            os.fsync(file.fileno())

        result = HeaderReader(temp_name)
        packed, result_end = describe(result)
        by_name = {audit['name']: audit for audit in audits}
        if result.data.nbytes != result_end or [(t.name, t.shape, t.dtype.name) for t in packed] != [
            (t.name, t.shape, by_name[t.name]['target']) for t in tensors
        ]:
            raise ValueError('output header failed tensor validation')
        del result
        os.link(temp_name, output)
    finally:
        if temp_name is not None:
            temp_name.unlink()
    return {'source': str(source), 'output': str(output), 'stable': stable,
            'types': dict(Counter(item['target'] for item in audits)), 'tensors': audits}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', nargs='?', type=Path)
    parser.add_argument('--stable', action='store_true')
    args = parser.parse_args()
    if args.output is None:
        header = HeaderReader(args.source)
        tensors, minimum_size = describe(header)
        print(json.dumps({'declared_minimum_bytes': minimum_size, 'tensor_data_offset': header.data_offset,
                          'types': dict(Counter(t.dtype.name for t in tensors)),
                          'tensors': [dict(name=t.name, shape=t.shape, dtype=t.dtype.name,
                                           bytes=t.size, offset=t.offset) for t in tensors]}, indent=2))
    else:
        print(json.dumps(convert(args.source, args.output, args.stable), indent=2))
