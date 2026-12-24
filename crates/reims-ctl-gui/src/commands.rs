//! The commands that reims-ctl's sentences name for the person to run in a terminal, so that each
//! can be copied: "add yourself to the kvm group (sudo usermod -aG kvm $USER) and log in again".

/// What a command starts with.
const STARTS: &[&str] = &["echo 0 | sudo ", "sudo ", "brew install "];
/// The words of the sentence that a command ends before.
const AFTER: &[&str] = &["and", "for", "from", "or", "then", "to", "turns", "which"];

/// The commands in `said`, each once, in their order.
pub fn of(said: &str) -> Vec<String> {
    let mut all: Vec<String> = Vec::new();
    let mut rest = said;
    while let Some((at, start)) = (STARTS.iter())
        .filter_map(|s| rest.find(s).map(|i| (i, *s)))
        .min_by_key(|(i, _)| *i)
    {
        let mut words: Vec<&str> = start.split_whitespace().collect();
        let own = words.len();
        for word in rest[at + start.len()..].split_whitespace() {
            if AFTER.contains(&word) {
                break;
            }
            let bare = ended(word);
            if !bare.is_empty() {
                words.push(bare);
            }
            if bare.len() < word.len() {
                break;
            }
        }
        let command = words.join(" ");
        if words.len() > own && !all.contains(&command) {
            all.push(command);
        }
        rest = &rest[at + start.len()..];
    }
    all
}

/// `word` without the marks that end the command in its sentence: a stop, or the bracket closed
/// that the command stands in. One within quotes is the command's.
fn ended(word: &str) -> &str {
    let bare = word.trim_end_matches([',', ';', ':', '.']);
    let open = |c: char| bare.matches(c).count();
    if bare.ends_with(')') && open(')') > open('(') {
        return ended(&bare[..bare.len() - 1]);
    }
    bare
}

#[cfg(test)]
mod tests {
    use super::of;

    #[test]
    fn a_command_ends_where_the_sentence_goes_on() {
        for (said, commands) in [
            (
                "add yourself to the kvm group (sudo usermod -aG kvm $USER) and log in again",
                &["sudo usermod -aG kvm $USER"][..],
            ),
            (
                "load KVM (sudo modprobe kvm_intel, or kvm_amd on an AMD CPU)",
                &["sudo modprobe kvm_intel"],
            ),
            (
                "echo 0 | sudo tee /sys/kernel/mm/x turns it off now, and the line x keeps it",
                &["echo 0 | sudo tee /sys/kernel/mm/x"],
            ),
            (
                "to apt's sources, then sudo apt install -t trixie-backports linux-image-amd64, \
                 and restart",
                &["sudo apt install -t trixie-backports linux-image-amd64"],
            ),
            (
                "upgrade to that release (sudo do-release-upgrade; on an LTS, first set Prompt)",
                &["sudo do-release-upgrade"],
            ),
            (
                "install it: sudo dnf install 'libepoxy.so.0()(64bit)'",
                &["sudo dnf install 'libepoxy.so.0()(64bit)'"],
            ),
            (
                " (AMD: sudo pacman -S --needed a b; Intel: sudo pacman -S --needed a c; NVIDIA: \
                 NVIDIA's own driver)",
                &["sudo pacman -S --needed a b", "sudo pacman -S --needed a c"],
            ),
            (
                "that have them: brew install dtc gtk+3.",
                &["brew install dtc gtk+3"],
            ),
            ("with sudo, brew or nothing at all", &[]),
        ] {
            assert_eq!(of(said), commands, "{said}");
        }
    }
}
