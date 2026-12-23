/// Which uses an instantiation runs: of each choice, the cover of the least cost whose uses
/// each have a kernel that claims them. `choices` is every cover, a choice's covers together:
/// the choice it is of, its uses (a bit a use) and what it costs. `claims` is the uses a kernel
/// claims. With the uses come the choices none of whose covers is claimed, those two of whose
/// claimed covers cost the least (a bit a choice), and what the covers taken of the uses
/// `within` cost.
const fn selected(
    choices: &[(u32, u128, u64)],
    claims: u128,
    within: u128,
) -> (u128, u128, u128, u64) {
    let (mut uses, mut none, mut tied, mut costs) = (0u128, 0u128, 0u128, 0u64);
    let mut at = 0;
    while at < choices.len() {
        let choice = choices[at].0;
        let (mut least, mut cover, mut found, mut tie) = (0u64, 0u128, false, false);
        while at < choices.len() && choices[at].0 == choice {
            let (_, candidate, cost) = choices[at];
            if candidate & !claims == 0 {
                if !found || cost < least {
                    (least, cover, found, tie) = (cost, candidate, true, false);
                } else if cost == least {
                    tie = true;
                }
            }
            at += 1;
        }
        uses |= cover;
        if !found {
            none |= 1 << choice;
        }
        if tie {
            tied |= 1 << choice;
        }
        if found && cover & !within == 0 {
            costs += least;
        }
    }
    (uses, none, tied, costs)
}
