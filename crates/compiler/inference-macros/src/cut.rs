/// Which cut of its loop an instantiation runs. A cut is whether each of its choices has a
/// cover the instantiation's kernels claim, what its iteration's costs, and the uses of the
/// body that is (a bit a use). The cut is the one whose iteration costs least; of those that
/// cost as little, which are one cover, the first, the shortest. With it, whether two that
/// cost the least are two covers. Where no cut is claimed, the first: it says what is not.
const fn cut(cuts: &[(bool, u64, u128)]) -> (usize, bool) {
    let (mut least, mut found, mut tied) = (0, false, false);
    let mut at = 0;
    while at < cuts.len() {
        let (claimed, cost, uses) = cuts[at];
        if claimed {
            if !found || cost < cuts[least].1 {
                (least, found, tied) = (at, true, false);
            } else if cost == cuts[least].1 && uses != cuts[least].2 {
                tied = true;
            }
        }
        at += 1;
    }
    (least, tied)
}
