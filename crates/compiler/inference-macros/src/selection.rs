/// Which uses an instantiation runs: of each choice, the cover of the least cost whose uses
/// each have a kernel that claims them. `choices` is every cover, a choice's covers together:
/// the choice it is of, its uses and what it costs. `claims` is the uses a kernel claims. A set
/// of uses is a bit a use, 64 a word. With the uses come the choices none of whose covers is
/// claimed, those two of whose claimed covers cost the least (a bit a choice), and what the
/// covers taken of the uses `within` cost.
const fn selected<const U: usize>(
    choices: &[(u32, [u64; U], u64)],
    claims: &[u64; U],
    within: &[u64; U],
) -> ([u64; U], u128, u128, u64) {
    let (mut uses, mut none, mut tied, mut costs) = ([0u64; U], 0u128, 0u128, 0u64);
    let mut at = 0;
    while at < choices.len() {
        let choice = choices[at].0;
        let (mut least, mut cover, mut found, mut tie) = (0u64, [0u64; U], false, false);
        while at < choices.len() && choices[at].0 == choice {
            let (_, candidate, cost) = choices[at];
            // Whether a kernel claims each of the candidate's uses.
            let (mut claimed, mut word) = (true, 0);
            while word < U {
                claimed = claimed && candidate[word] & !claims[word] == 0;
                word += 1;
            }
            if claimed {
                if !found || cost < least {
                    (least, cover, found, tie) = (cost, candidate, true, false);
                } else if cost == least {
                    tie = true;
                }
            }
            at += 1;
        }
        let (mut inside, mut word) = (true, 0);
        while word < U {
            uses[word] |= cover[word];
            inside = inside && cover[word] & !within[word] == 0;
            word += 1;
        }
        if !found {
            none |= 1 << choice;
        }
        if tie {
            tied |= 1 << choice;
        }
        if found && inside {
            costs += least;
        }
    }
    (uses, none, tied, costs)
}
