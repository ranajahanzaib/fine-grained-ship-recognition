export function readNpyFloat32(buffer) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (
    bytes.length < 12 ||
    ![0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59].every(
      (value, index) => bytes[index] === value,
    )
  ) {
    throw new Error("Processed sample is not a NumPy array.");
  }
  const major = bytes[6];
  const headerSize = major === 1 ? 2 : major === 2 || major === 3 ? 4 : 0;
  if (!headerSize || bytes.length < 8 + headerSize)
    throw new Error("Unsupported NumPy array version.");
  const headerLength =
    headerSize === 2 ? view.getUint16(8, true) : view.getUint32(8, true);
  const dataOffset = 8 + headerSize + headerLength;
  if (dataOffset > bytes.length || dataOffset > 65536)
    throw new Error("Invalid NumPy header.");
  const header = new TextDecoder("latin1").decode(
    bytes.subarray(8 + headerSize, dataOffset),
  );
  const dtype = header.match(/['"]descr['"]\s*:\s*['"]([^'"]+)['"]/);
  const order = header.match(/['"]fortran_order['"]\s*:\s*(True|False)/);
  const shape = header.match(
    /['"]shape['"]\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,?\s*\)/,
  );
  if (
    !dtype ||
    !/^<[f]4$|^=[f]4$/.test(dtype[1]) ||
    !order ||
    order[1] !== "False" ||
    !shape
  ) {
    throw new Error(
      "Processed sample must be a C-order, two-dimensional float32 array.",
    );
  }
  const height = Number(shape[1]);
  const width = Number(shape[2]);
  const count = height * width;
  if (
    height !== width ||
    height < 1 ||
    height > 1024 ||
    !Number.isSafeInteger(count) ||
    dataOffset + count * 4 !== bytes.length
  ) {
    throw new Error("Processed sample dimensions or payload are invalid.");
  }
  const values = new Float32Array(count);
  for (let index = 0; index < count; index += 1) {
    const value = view.getFloat32(dataOffset + index * 4, true);
    if (!Number.isFinite(value) || value < 0 || value > 1)
      throw new Error(
        "Processed sample values must be finite normalized intensity in [0,1].",
      );
    values[index] = value;
  }
  return { side: height, values };
}

export function resizeBilinear(source, sourceSide, targetSide) {
  if (
    !Number.isInteger(sourceSide) ||
    !Number.isInteger(targetSide) ||
    sourceSide < 1 ||
    sourceSide > 1024 ||
    targetSide < 1 ||
    targetSide > 1024 ||
    source.length !== sourceSide * sourceSide
  ) {
    throw new Error("Invalid square image or resize dimensions.");
  }
  if (sourceSide === targetSide) return Array.from(source);
  const output = new Array(targetSide * targetSide);
  for (let y = 0; y < targetSide; y += 1) {
    const sourceY = Math.max(
      0,
      Math.min(sourceSide - 1, ((y + 0.5) * sourceSide) / targetSide - 0.5),
    );
    const y0 = Math.floor(sourceY);
    const y1 = Math.min(sourceSide - 1, y0 + 1);
    const fy = sourceY - y0;
    for (let x = 0; x < targetSide; x += 1) {
      const sourceX = Math.max(
        0,
        Math.min(sourceSide - 1, ((x + 0.5) * sourceSide) / targetSide - 0.5),
      );
      const x0 = Math.floor(sourceX);
      const x1 = Math.min(sourceSide - 1, x0 + 1);
      const fx = sourceX - x0;
      const top =
        source[y0 * sourceSide + x0] * (1 - fx) +
        source[y0 * sourceSide + x1] * fx;
      const bottom =
        source[y1 * sourceSide + x0] * (1 - fx) +
        source[y1 * sourceSide + x1] * fx;
      output[y * targetSide + x] = Math.max(
        0,
        Math.min(1, top * (1 - fy) + bottom * fy),
      );
    }
  }
  return output;
}
