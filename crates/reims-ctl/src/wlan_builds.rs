//! The macOS builds the guest's Wi-Fi drivers start on, read from the drivers' own list,
//! guest/wlan/src/RwlnBuild.hpp. The build script reads it at each build (`build.rs`) and writes it
//! as the constants `wireless.rs` includes; the crate compiles this module for its tests alone. So
//! reims-ctl keeps no list of its own, which could say of a macOS the drivers know that it has no
//! Wi-Fi.
//!
//! In that file each kernel is a line, whose comment names the macOS releases with it:
//! `"xnu-...", // macOS 14.8.9 (23J631), 14.8.10 (23J643)`. One after a semicolon,
//! `; 11.7.10 (20G1427) too`, is a release the drivers start on and which no guest has run: it is
//! no reason to tell a user anything, and not named as one that works. So is one whose own kernel
//! lies between two that guests have run, and which was only compared with them:
//! `"xnu-...", // macOS 15.8.3 (24H241), compared alone`. The arm64 kernels come first, up to the
//! drivers with AWDL.

/// What ends the arm64 kernels in the drivers' list.
const X86_64_FROM: &str = "#elif RWLN_AWDL";

/// A release of macOS, its version and its build.
pub type Build = (String, String);

/// One architecture's part of the list, each release once, the oldest first.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Builds {
    /// Those a guest has run.
    pub run: Vec<Build>,
    /// Those that only share a kernel with one of them, or were only compared with two of them.
    pub too: Vec<Build>,
}

/// The arm64 part of the drivers' list `text` and the x86-64 one, or what is wrong with it.
pub fn parse(text: &str) -> Result<(Builds, Builds), String> {
    let (arm64, x86_64) =
        (text.split_once(X86_64_FROM)).ok_or_else(|| format!("the list has no {X86_64_FROM}"))?;
    Ok((part(arm64)?, part(x86_64)?))
}

fn part(text: &str) -> Result<Builds, String> {
    let mut builds = Builds::default();
    for line in text.lines().map(str::trim) {
        if !line.starts_with("\"xnu-") {
            continue;
        }
        let (_, said) =
            (line.split_once("// macOS ")).ok_or_else(|| format!("no macOS: {line}"))?;
        let (run, too) = match (said.split_once("; "), said.strip_suffix(", compared alone")) {
            (None, Some(compared)) => (None, Some(compared)),
            (Some((run, too)), _) => {
                let too =
                    (too.strip_suffix(" too")).ok_or_else(|| format!("no \"too\": {line}"))?;
                (Some(run), Some(too))
            }
            (None, None) => (Some(said), None),
        };
        for (said, to) in [(run, &mut builds.run), (too, &mut builds.too)] {
            for one in said.into_iter().flat_map(|said| said.split(", ")) {
                let build = release(one).ok_or_else(|| format!("no release and build: {line}"))?;
                if !to.contains(&build) {
                    to.push(build);
                }
            }
        }
    }
    if builds.run.is_empty() {
        return Err("the list has no kernel".into());
    }
    builds.run.sort_by_key(|(version, _)| numbers(version));
    builds.too.sort_by_key(|(version, _)| numbers(version));
    Ok(builds)
}

/// `14.8.9 (23J631)`.
fn release(said: &str) -> Option<Build> {
    let (version, build) = said.strip_suffix(')')?.split_once(" (")?;
    let whole = numbers(version).len() == version.split('.').count();
    let named = build.starts_with(|c: char| c.is_ascii_digit())
        && build.chars().all(|c| c.is_ascii_alphanumeric());
    (whole && named).then(|| (version.into(), build.into()))
}

fn numbers(version: &str) -> Vec<u32> {
    version.split('.').filter_map(|n| n.parse().ok()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(version: &str, build: &str) -> Build {
        (version.into(), build.into())
    }

    /// Each release is taken once, though both x86-64 drivers name it, by its version's numbers.
    #[test]
    fn the_drivers_list_is_read() {
        let list = "\
#if defined(__arm64e__)
    \"xnu-3~5\", // macOS 26.6.2 (25G83)
#elif RWLN_AWDL && RWLN_MACOS >= 26
    \"xnu-2~1\", // macOS 14.8.9 (23J631), 14.8.10 (23J643)
#elif RWLN_MACOS >= 14
    \"xnu-2~1\", // macOS 14.8.9 (23J631), 14.8.10 (23J643)
    \"xnu-3~1\", // macOS 15.8.3 (24H241), compared alone
#else // the oldest
    \"xnu-1~1\", // macOS 11.7.11 (20G1443); 11.7.10 (20G1427) too
#endif
";
        let (arm64, x86_64) = parse(list).unwrap();
        assert_eq!(arm64.run, [build("26.6.2", "25G83")]);
        assert_eq!(arm64.too, []);
        let run = [
            build("11.7.11", "20G1443"),
            build("14.8.9", "23J631"),
            build("14.8.10", "23J643"),
        ];
        assert_eq!(x86_64.run, run);
        let too = [build("11.7.10", "20G1427"), build("15.8.3", "24H241")];
        assert_eq!(x86_64.too, too);
    }

    /// A line that says no release stops the build, as reims-ctl would call it one without Wi-Fi.
    #[test]
    fn a_list_that_says_too_little_is_refused() {
        let with = |line: &str| {
            parse(&format!(
                "\"xnu-3~5\", // macOS 26.6.2 (25G83)\n#elif RWLN_AWDL\n{line}\n"
            ))
        };
        assert!(with("\"xnu-1~1\", // macOS 14.8.9 (23J631)").is_ok());
        for line in [
            "",
            "\"xnu-1~1\",",
            "\"xnu-1~1\", // macOS 14.8.9",
            "\"xnu-1~1\", // macOS 14.x (23J631)",
            "\"xnu-1~1\", // macOS 14.8.9 (23J631), 14.8.10",
            "\"xnu-1~1\", // macOS 11.7.11 (20G1443); 11.7.10 (20G1427)",
            "\"xnu-1~1\", // macOS 15.8.3 (24H241), compared",
        ] {
            assert!(with(line).is_err(), "{line}");
        }
        assert!(parse("\"xnu-3~5\", // macOS 26.6.2 (25G83)\n").is_err());
    }
}
