#!/usr/bin/env node
"use strict";

const fs = require("fs");
const path = require("path");
const os = require("os");
const { spawnSync, execFileSync } = require("child_process");
const pkg = require("../package.json");
const { ensureBinary } = require("../scripts/postinstall.js");

const IS_WIN = process.platform === "win32";
const BIN_NAME = IS_WIN ? "fuzzy-engine.exe" : "fuzzy-engine";
const ENGINE_PATH = path.join(__dirname, BIN_NAME);

function resolveEngine() {
  if (fs.existsSync(ENGINE_PATH)) {
    return ENGINE_PATH;
  }
  return BIN_NAME;
}

function detectShell(explicit) {
  if (explicit) return explicit.toLowerCase();
  if (IS_WIN) return "powershell";
  const shellEnv = process.env.SHELL || "";
  if (shellEnv.includes("zsh")) return "zsh";
  return "bash";
}

function appendHookIfMissing(filePath, marker, snippet) {
  const dir = path.dirname(filePath);
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
  const existing = fs.existsSync(filePath) ? fs.readFileSync(filePath, "utf8") : "";
  if (existing.includes(marker)) {
    console.log(`Shell hook already present in ${filePath}`);
    return;
  }
  const block = `\n# ${marker}\n${snippet.trim()}\n`;
  fs.appendFileSync(filePath, block, "utf8");
  console.log(`Added fuzzy-cli shell hook to ${filePath}`);
}

function setupShell(explicitShell) {
  const engine = resolveEngine();
  const shell = detectShell(explicitShell);
  const snippet = execFileSync(engine, ["--print-shell-hook", shell], {
    encoding: "utf8",
  });
  const marker = "fuzzy-cli shell integration (npm)";

  if (shell === "zsh") {
    const rc = path.join(os.homedir(), ".zshrc");
    appendHookIfMissing(rc, marker, snippet);
    console.log("Reload your shell with: source ~/.zshrc");
    return 0;
  }

  if (shell === "bash") {
    const rc = path.join(os.homedir(), ".bashrc");
    appendHookIfMissing(rc, marker, snippet);
    console.log("Reload your shell with: source ~/.bashrc");
    return 0;
  }

  if (shell === "powershell" || shell === "ps1" || shell === "pwsh") {
    const res = spawnSync(
      "powershell",
      ["-NoProfile", "-Command", "$PROFILE"],
      { encoding: "utf8" }
    );
    const profilePath = (res.stdout || "").trim();
    if (!profilePath) {
      console.log(snippet);
      console.error("Could not detect PowerShell $PROFILE path. Paste the snippet above into $PROFILE.");
      return 1;
    }
    appendHookIfMissing(profilePath, marker, snippet);
    console.log("Reload PowerShell with: . $PROFILE");
    return 0;
  }

  if (shell === "cmd") {
    const batPath = path.join(__dirname, "fuzzy.bat");
    fs.writeFileSync(batPath, snippet.replace(/\n/g, "\r\n"), "utf8");
    console.log(`Wrote Command Prompt wrapper to ${batPath}`);
    return 0;
  }

  console.error(`Unsupported shell: ${shell}. Use zsh, bash, powershell, or cmd.`);
  return 1;
}

async function main() {
  if (!fs.existsSync(ENGINE_PATH)) {
    console.error(`Downloading fuzzy-cli v${pkg.version} standalone binary...`);
    await ensureBinary({ quietStdout: true });
  }

  const args = process.argv.slice(2);
  if (args[0] === "--setup-shell") {
    const code = setupShell(args[1]);
    process.exit(code);
  }

  const engine = resolveEngine();
  const res = spawnSync(engine, args, { stdio: "inherit" });
  if (res.error) {
    console.error(
      `[fuzzy-cli] Could not run ${engine}: ${res.error.message}\n` +
        `Try reinstalling with: npm install -g fuzzy-cli`
    );
    process.exit(1);
  }
  process.exit(res.status === null ? 1 : res.status);
}

main();
