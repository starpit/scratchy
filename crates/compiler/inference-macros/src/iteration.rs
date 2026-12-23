/// The uses of a loop's body an instantiation runs an iteration, however the loop is cut, a
/// bit a use: `uncut` is which of them each use of the cut's iteration is, the first of which
/// is the cut's use `from`. `selected` is the uses it runs of the cut, a bit a use, 64 a word.
const fn iteration<const U: usize>(selected: &[u64; U], from: u32, uncut: &[u32]) -> u128 {
    let mut uses = 0u128;
    let mut at = 0;
    while at < uncut.len() {
        let used = from as usize + at;
        if selected[used / 64] >> (used % 64) & 1 == 1 {
            uses |= 1 << uncut[at];
        }
        at += 1;
    }
    uses
}
