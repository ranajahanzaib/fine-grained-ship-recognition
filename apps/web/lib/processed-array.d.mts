export function readNpyFloat32(buffer: Uint8Array | ArrayBuffer): {
  side: number;
  values: Float32Array;
};
export function resizeBilinear(
  source: ArrayLike<number>,
  sourceSide: number,
  targetSide: number,
): number[];
