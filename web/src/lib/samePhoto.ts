/** Compare file contents rather than names. Read bounded chunks so a second large
 * phone photo does not require holding both files in memory. */
export async function samePhoto(a: Blob, b: Blob): Promise<boolean> {
  if (a === b) return true;
  if (a.size !== b.size) return false;
  const chunk = 256 * 1024;
  for (let i = 0; i < a.size; i += chunk) {
    const [left, right] = await Promise.all([a, b].map(async f =>
      new Uint8Array(await f.slice(i, i + chunk).arrayBuffer())));
    if (!left.every((value, j) => value === right[j])) return false;
  }
  return true;
}
