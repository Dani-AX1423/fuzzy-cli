#!/usr/bin/env node
"use strict";

const https = require("https");
const fs = require("fs");
const path = require("path");
const os = require("os");
const zlib = require("zlib");
const { execFileSync, spawnSync } = require("child_process");

const pkg = require("../package.json");
const VERSION = pkg.version;
const REPO = process.env.FUZZY_CLI_REPO || "Dani-AX1423/fuzzy-cli";
const BIN_DIR = path.resolve(__dirname, "..", "bin");
const IS_WIN = process.platform === "win32";
const IS_LINUX = process.platform === "linux";

function getStorageDir() {
  if (IS_WIN) {
    const base = process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local");
    return path.join(base, "fuzzy-cli");
  }
  return path.join(os.homedir(), ".local", "share", "fuzzy-cli");
}

function downloadFile(url, destPath, redirectsLeft = 5) {
  return new Promise((resolve, reject) => {
    if (redirectsLeft <= 0) {
      reject(new Error(`Too many redirects while downloading ${url}`));
      return;
    }
    const req = https.get(
      url,
      { headers: { "User-Agent": `fuzzy-cli-npm/${VERSION}` } },
      (res) => {
        if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
          res.resume();
          const nextUrl = new URL(res.headers.location, url).toString();
          downloadFile(nextUrl, destPath, redirectsLeft - 1).then(resolve, reject);
          return;
        }
        if (res.statusCode !== 200) {
          res.resume();
          reject(new Error(`Download failed with HTTP ${res.statusCode}: ${url}`));
          return;
        }
        const out = fs.createWriteStream(destPath);
        res.pipe(out);
        out.on("finish", () => out.close(() => resolve(destPath)));
        out.on("error", (err) => {
          fs.rmSync(destPath, { force: true });
          reject(err);
        });
      }
    );
    req.on("error", (err) => {
      fs.rmSync(destPath, { force: true });
      reject(err);
    });
  });
}

function extractTarGzFallback(archivePath, targetFileName, destPath) {
  // Minimal pure-Node gzip + ustar extractor used only if `tar` is unavailable.
  const raw = zlib.gunzipSync(fs.readFileSync(archivePath));
  let offset = 0;
  while (offset + 512 <= raw.length) {
    const header = raw.subarray(offset, offset + 512);
    if (header.every((b) => b === 0)) break;
    const name = header.subarray(0, 100).toString("utf8").replace(/\0.*$/, "");
    const sizeStr = header.subarray(124, 136).toString("utf8").replace(/\0.*$/, "").trim();
    const size = parseInt(sizeStr || "0", 8);
    const dataStart = offset + 512;
    const dataEnd = dataStart + size;
    if (path.basename(name) === targetFileName) {
      fs.writeFileSync(destPath, raw.subarray(dataStart, dataEnd));
      return true;
    }
    offset = dataStart + Math.ceil(size / 512) * 512;
  }
  return false;
}

function extractArchive(archivePath, tmpExtractDir, binaryName) {
  fs.mkdirSync(tmpExtractDir, { recursive: true });
  const targetBin = path.join(BIN_DIR, binaryName);

  if (IS_WIN) {
    execFileSync(
      "powershell",
      [
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        `Expand-Archive -LiteralPath '${archivePath.replace(/'/g, "''")}' -DestinationPath '${tmpExtractDir.replace(/'/g, "''")}' -Force`,
      ],
      { stdio: "inherit" }
    );
    const extracted = path.join(tmpExtractDir, binaryName);
    if (!fs.existsSync(extracted)) {
      throw new Error(`Expected ${binaryName} inside ${archivePath}`);
    }
    fs.copyFileSync(extracted, targetBin);
    return targetBin;
  }

  try {
    execFileSync("tar", ["-xzf", archivePath, "-C", tmpExtractDir], { stdio: "inherit" });
    const extracted = path.join(tmpExtractDir, binaryName);
    if (!fs.existsSync(extracted)) {
      throw new Error(`Expected ${binaryName} inside ${archivePath}`);
    }
    fs.copyFileSync(extracted, targetBin);
  } catch {
    const ok = extractTarGzFallback(archivePath, binaryName, targetBin);
    if (!ok) {
      throw new Error(`Failed to extract ${binaryName} from ${archivePath}`);
    }
  }
  fs.chmodSync(targetBin, 0o755);
  return targetBin;
}

function printNextSteps(log) {
  log("");
  log("fuzzy-cli binary installed!");
  log("To enable live `cd` and `[y/N]` OPEN: integration in your shell, run:");
  log("  fuzzy --setup-shell");
  log("");
}

async function ensureBinary(options = {}) {
  const quietStdout = Boolean(options.quietStdout);
  const log = quietStdout ? console.error : console.log;
  const warn = console.error;
  const stdioMode = quietStdout ? ["ignore", "pipe", "inherit"] : "inherit";

  if (process.env.FUZZY_CLI_SKIP_DOWNLOAD === "1") {
    log("Skipping fuzzy-cli binary download (FUZZY_CLI_SKIP_DOWNLOAD=1).");
    return false;
  }

  if (!IS_WIN && !IS_LINUX) {
    warn(
      `[fuzzy-cli] Unsupported platform (${process.platform}). ` +
        `Only Linux and Windows standalone binaries are published.`
    );
    return false;
  }

  const assetName = IS_WIN
    ? "fuzzy-cli-windows-x64.zip"
    : "fuzzy-cli-linux-x64.tar.gz";
  const binaryName = IS_WIN ? "fuzzy-engine.exe" : "fuzzy-engine";
  const url = `https://github.com/${REPO}/releases/download/v${VERSION}/${assetName}`;

  fs.mkdirSync(BIN_DIR, { recursive: true });
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "fuzzy-cli-npm-"));
  const archivePath = path.join(tmpDir, assetName);
  const extractDir = path.join(tmpDir, "extract");

  try {
    log(`[fuzzy-cli] Downloading ${assetName} from ${url}...`);
    await downloadFile(url, archivePath);
    const binPath = extractArchive(archivePath, extractDir, binaryName);

    const weightsPath = path.join(getStorageDir(), "weights.npz");
    if (!fs.existsSync(weightsPath)) {
      log("[fuzzy-cli] Running initial setup (--setup)...");
      const res = spawnSync(binPath, ["--setup"], { stdio: stdioMode });
      if (quietStdout && res.stdout) {
        process.stderr.write(res.stdout);
      }
      if (res.status !== 0) {
        warn("[fuzzy-cli] Initial --setup exited non-zero; it will retry on first run.");
      }
    }

    if (!quietStdout) {
      printNextSteps(log);
    }
    return true;
  } catch (err) {
    warn(`[fuzzy-cli] Download warning: ${err.message}`);
    warn(
      `[fuzzy-cli] You can download ${assetName} manually from https://github.com/${REPO}/releases`
    );
    return false;
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

module.exports = { ensureBinary };

if (require.main === module) {
  ensureBinary();
}
