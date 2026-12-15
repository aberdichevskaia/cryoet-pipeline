# Installing the assistant

The assistant runs in one of two clients:

- **Claude Code**, Anthropic's, for a Claude account;
- **Codex**, OpenAI's, for a ChatGPT account.

Install the one your account is for, once, on the machine where you will run
`scripts/assistant`: on a cluster, that is the login node, or an interactive
job such as `slogin`. Each client installs into your home folder and needs no
administrator. The clients take about half a gigabyte (Claude Code) and a
gigabyte (Codex) of your home, plus their sessions.

## Claude Code

You need a Claude subscription that includes Claude Code: Pro, Max, Team or
Enterprise.

If `claude --version` already prints a version, skip to the sign-in.
Otherwise install it:

```bash
curl -fsSL https://claude.ai/install.sh | bash
```

It puts `claude` in `~/.local/bin`. Open a new terminal if `claude --version`
does not find it afterwards.

Sign in once, from any folder:

```bash
claude
```

Claude Code prints a link: open it in a browser on your own computer, sign in
with your Claude account, and paste the code it gives you back into the
terminal. Type `/exit` to leave.

## Codex

You need a ChatGPT plan; Codex is part of every plan, from Free to
Enterprise.

**First, allow device code login on your account.** On a cluster there is no
browser, so Codex signs in with a device code that you enter in a browser on
your own computer. ChatGPT accepts that only once device code login is
enabled:

- on a personal plan, turn it on yourself, in ChatGPT's security settings;
- in a Business, Enterprise or Edu workspace, your workspace's admin turns it
  on, in the workspace's permissions.

Without it, the sign-in below fails. The other way in is a browser login
through an SSH tunnel; [README.md](README.md#signing-in-to-codex-on-a-cluster)
says how.

If `codex --version` already prints a version, skip to the sign-in.
Otherwise install it:

```bash
curl -fsSL https://chatgpt.com/codex/install.sh | sh
```

Open a new terminal if `codex --version` does not find it afterwards.

Sign in once, through the launcher, from your clone of the repository:

```bash
scripts/assistant --codex --login
```

Over SSH the launcher asks for a device code: open the link it prints in a
browser on your own computer, sign in with your ChatGPT account (your
workspace's, if you have one), and enter the one-time code it shows.

Sign in this way and not with `codex login`. The assistant's Codex keeps its
own sign-in and settings in `~/.tomobear-assistant/codex`, apart from any Codex
of your own. Treat `~/.tomobear-assistant/codex/auth.json` like a password: keep
it out of the repository and out of shared folders.

If Codex is the only client you will use, this line in `~/.bashrc` makes
`scripts/assistant` start Codex without `--codex`:

```bash
export TOMOBEAR_ASSISTANT_BACKEND=codex
```

## Before the first session: no training on your data

In a session, the text the assistant reads goes to Anthropic, or to OpenAI
in Codex: log excerpts, file paths, lane files, QC records, and any picture it
opens. The frames and the tomograms do not. Make sure your account's terms
exclude training on that text:

- **Claude**: a Team or Enterprise seat excludes it by default. On a personal
  Pro or Max plan, turn off the setting that lets Anthropic use your chats to
  improve its models (claude.ai → Settings → Privacy).
- **ChatGPT**: a Business, Enterprise or Edu workspace excludes it by
  default. On a personal plan, turn off **Improve the model for everyone**
  (ChatGPT → Settings → Data controls), and **Include environments** in
  Codex's settings, which the first does not change.

## Starting it

From your clone:

```bash
scripts/assistant
```

or, for Codex:

```bash
scripts/assistant --codex
```

Start the client for the pipeline only through the launcher: it is what
gives it the pipeline's rules, skills and guard. [README.md](README.md) lists
the launcher's options; the RyR1 tutorial
([docs/tutorials/ryr1-with-assistant.md](../docs/tutorials/ryr1-with-assistant.md))
goes on from here, step 3.
