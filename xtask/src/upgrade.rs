use super::{cargo, destination, output, run};
use anyhow::{Context, Result, ensure};
use std::{
    fs::{File, OpenOptions},
    path::Path,
    process::Command,
};

fn update_checkout(root: &Path) -> Result<()> {
    let git = |args: &[&str]| output(Command::new("git").current_dir(root).args(args));
    ensure!(
        git(&["branch", "--show-current"])?.trim() == "main",
        "Switch to main to upgrade the installed app from origin/main."
    );
    ensure!(
        git(&["status", "--porcelain", "--untracked-files=normal"])?.is_empty(),
        "The checkout has local changes. Use a clean checkout or keep building your local changes with cargo xtask install."
    );
    git(&[
        "fetch",
        "origin",
        "+refs/heads/main:refs/remotes/origin/main",
    ])?;
    let target = git(&["rev-parse", "--verify", "refs/remotes/origin/main^{commit}"])?;
    let revision = target.trim();
    ensure!(
        Command::new("git")
            .current_dir(root)
            .args(["merge-base", "--is-ancestor", "HEAD", revision])
            .status()?
            .success(),
        "Local main contains commits outside origin/main. Resolve the branches before upgrading."
    );
    git(&["merge", "--ff-only", revision])?;
    println!("Source revision: {revision}");
    Ok(())
}

fn upgrade_lock(path: &Path) -> Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    file.try_lock().context(
        "Another upgrade is using this checkout or app. Wait for it to finish and retry.",
    )?;
    Ok(file)
}

pub(super) fn run_upgrade(root: &Path, allow_permission_reset: bool, legacy: bool) -> Result<()> {
    let git_lock = output(Command::new("git").current_dir(root).args([
        "rev-parse",
        "--git-path",
        "nemo-upgrade.lock",
    ]))?;
    let _checkout_lock = upgrade_lock(&root.join(git_lock.trim()))?;
    let app = destination(None)?;
    let parent = app.parent().context("App has no parent directory")?;
    std::fs::create_dir_all(parent)?;
    let name = app
        .file_name()
        .context("App has no filename")?
        .to_string_lossy();
    let _app_lock = upgrade_lock(&parent.join(format!(".{name}.upgrade.lock")))?;
    update_checkout(root)?;
    // Run the updated checkout's build and install logic after the fast-forward.
    if legacy {
        run(cargo().args(["xtask", "runtime"]))?;
    } else {
        super::sync_twin_engine_env(root)?;
    }
    let mut install = cargo();
    install.args(["xtask", "install"]);
    if legacy {
        install.arg("--legacy");
    }
    if allow_permission_reset {
        install.arg("--allow-permission-reset");
        eprintln!("You allowed an identity change. macOS may ask you to grant permissions again.");
    }
    run(&mut install)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn concurrent_upgrade_can_retry_after_owner_exits() {
        // Another test can fork while we hold the file, briefly keeping the
        // lock alive after drop. Give the owner its own process and test exit.
        const OWNER: &str = "NEMO_TEST_UPGRADE_LOCK";
        if let Some(path) = std::env::var_os(OWNER) {
            let path = Path::new(&path);
            let _owner = upgrade_lock(path).unwrap();
            assert!(upgrade_lock(path).is_err());
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("upgrade.lock");
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "upgrade::tests::concurrent_upgrade_can_retry_after_owner_exits",
            ])
            .env(OWNER, &path)
            .status()
            .unwrap();
        assert!(status.success() && path.exists());
        upgrade_lock(&path).unwrap();
    }

    #[test]
    fn upgrade_fast_forwards_and_preserves_unpublished_work() {
        let temp = tempfile::tempdir().unwrap();
        let upstream = temp.path().join("upstream");
        let local = temp.path().join("local");
        fs::create_dir(&upstream).unwrap();
        let git = |dir: &Path, args: &[&str]| {
            output(
                Command::new("git")
                    .current_dir(dir)
                    .args([
                        "-c",
                        "user.name=Nemo Test",
                        "-c",
                        "user.email=test@localhost",
                        "-c",
                        "commit.gpgSign=false",
                    ])
                    .args(args),
            )
            .unwrap()
        };
        git(&upstream, &["init", "-b", "main"]);
        git(&upstream, &["commit", "--allow-empty", "-m", "initial"]);
        git(temp.path(), &["clone", "upstream", "local"]);
        git(&upstream, &["commit", "--allow-empty", "-m", "upgrade"]);
        fs::write(local.join("personal"), "local").unwrap();
        assert!(update_checkout(&local).is_err());
        assert_eq!(fs::read(local.join("personal")).unwrap(), b"local");
        fs::remove_file(local.join("personal")).unwrap();
        update_checkout(&local).unwrap();
        assert_eq!(
            git(&local, &["rev-parse", "HEAD"]),
            git(&upstream, &["rev-parse", "HEAD"])
        );
        git(&local, &["commit", "--allow-empty", "-m", "local commit"]);
        let ahead = git(&local, &["rev-parse", "HEAD"]);
        assert!(update_checkout(&local).is_err());
        assert_eq!(ahead, git(&local, &["rev-parse", "HEAD"]));
        git(&local, &["switch", "-c", "feature"]);
        assert!(update_checkout(&local).is_err());
    }
}
