import assert from "node:assert/strict";
import { test } from "node:test";
import { readNpyFloat32, resizeBilinear } from "./processed-array.mjs";

function npyFloat32(
  values,
  { dtype = "<f4", fortran = false, shape = [2, 2] } = {},
) {
  const raw = Buffer.from(
    `{'descr': '${dtype}', 'fortran_order': ${fortran ? "True" : "False"}, 'shape': (${shape.join(", ")},), }`,
    "latin1",
  );
  const headerLength = Math.ceil((10 + raw.length + 1) / 16) * 16 - 10;
  const header = Buffer.alloc(headerLength, 0x20);
  raw.copy(header);
  header[headerLength - 1] = 0x0a;
  const prefix = Buffer.alloc(10);
  Buffer.from([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0]).copy(prefix);
  prefix.writeUInt16LE(headerLength, 8);
  const data = Buffer.alloc(values.length * 4);
  values.forEach((value, index) => data.writeFloatLE(value, index * 4));
  return Buffer.concat([prefix, header, data]);
}

test("reads a C-order normalized float32 NumPy image", () => {
  const parsed = readNpyFloat32(npyFloat32([0, 0.25, 0.5, 1]));
  assert.equal(parsed.side, 2);
  assert.deepEqual(Array.from(parsed.values), [0, 0.25, 0.5, 1]);
  const bytes = npyFloat32([0, 0.25, 0.5, 1]);
  const arrayBuffer = bytes.buffer.slice(
    bytes.byteOffset,
    bytes.byteOffset + bytes.byteLength,
  );
  assert.deepEqual(
    Array.from(readNpyFloat32(arrayBuffer).values),
    [0, 0.25, 0.5, 1],
  );
});

test("rejects unsupported, non-square, or non-normalized arrays", () => {
  assert.throws(() => readNpyFloat32(Buffer.from("not-npy")), /NumPy array/);
  assert.throws(
    () => readNpyFloat32(npyFloat32([0, 1, 2, 3], { dtype: "<f8" })),
    /float32/,
  );
  assert.throws(
    () => readNpyFloat32(npyFloat32([0, 1, 2, 3], { shape: [1, 4] })),
    /dimensions/,
  );
  assert.throws(
    () => readNpyFloat32(npyFloat32([0, 1, 2, 3.5])),
    /normalized intensity/,
  );
});

test("resizes with half-pixel bilinear coordinates and preserves identity sizes", () => {
  assert.deepEqual(resizeBilinear([0, 1, 0.5, 1], 2, 2), [0, 1, 0.5, 1]);
  assert.deepEqual(resizeBilinear([0, 1, 0.5, 1], 2, 1), [0.625]);
  assert.throws(() => resizeBilinear([1], 2, 1), /dimensions/);
});
