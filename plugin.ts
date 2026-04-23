/**
 * Privacy Filter - OpenClaw Plugin
 *
 * HIPAA-compliant de-identification using OpenAI's Privacy Filter model.
 * Strips PII/PHI locally before text is sent to cloud LLMs.
 * Server auto-starts when plugin loads.
 */

import { spawn, ChildProcess } from "child_process";
import { join, dirname } from "path";
import { fileURLToPath } from "url";

const getPluginDir = (): string => {
  try {
    return dirname(fileURLToPath(import.meta.url));
  } catch {
    return __dirname;
  }
};

interface PluginConfig {
  port?: number;
  autoStart?: boolean;
}

interface ToolResult {
  content: Array<{ type: string; text: string }>;
}

interface HealthCheckResult {
  status: "ok" | "warn" | "error";
  message?: string;
  details?: Record<string, unknown>;
}

interface ToolContext {
  sessionKey?: string;
  agentId?: string;
  workspaceDir?: string;
  sandboxed?: boolean;
}

type ToolDefinition = {
  name: string;
  description: string;
  parameters: object;
  execute: (id: string, params: Record<string, unknown>) => Promise<ToolResult>;
};

type ToolFactory = (ctx: ToolContext) => ToolDefinition | ToolDefinition[] | null | undefined;

interface CliContext {
  program: {
    command: (name: string) => {
      description: (desc: string) => CliContext["program"];
      action: (handler: (...args: unknown[]) => void | Promise<void>) => CliContext["program"];
    };
  };
  config: PluginConfig;
  logger: { info: (msg: string) => void; error: (msg: string) => void };
}

interface PluginApi {
  registerTool: (tool: ToolDefinition | ToolFactory, options?: { optional?: boolean }) => void;
  registerCommand: (cmd: { name: string; description: string; handler: (args: string[]) => Promise<void> }) => void;
  registerCli?: (registrar: (ctx: CliContext) => void | Promise<void>, opts?: { commands?: string[] }) => void;
  registerRpc?: (name: string, handler: (params: Record<string, unknown>) => Promise<unknown>) => void;
  registerHealthCheck?: (name: string, check: () => Promise<HealthCheckResult>) => void;
  config: PluginConfig;
  log: { info: (msg: string) => void; error: (msg: string) => void };
}

let serverProcess: ChildProcess | null = null;

async function startServer(pluginDir: string, port: number, log: PluginApi["log"]): Promise<ChildProcess> {
  const serverPath = join(pluginDir, "server.py");
  const proc = spawn("uv", ["run", "--python", "3.11", "--with", "transformers[torch]", "--with", "torch", "python3", serverPath], {
    cwd: pluginDir,
    env: { ...process.env, PRIVACY_FILTER_PORT: String(port) },
    stdio: ["ignore", "pipe", "pipe"],
    detached: false,
  });

  proc.stdout?.on("data", (data: Buffer) => {
    const msg = data.toString().trim();
    if (msg) log?.info?.(`[server] ${msg}`);
  });

  proc.stderr?.on("data", (data: Buffer) => {
    const msg = data.toString().trim();
    if (msg && !msg.includes("UserWarning") && !msg.includes("FutureWarning")) {
      log?.error?.(`[server] ${msg}`);
    }
  });

  proc.on("error", (err) => {
    log?.error?.(`Server process error: ${err.message}`);
    serverProcess = null;
  });

  proc.on("exit", (code) => {
    if (code !== 0 && code !== null) log?.error?.(`Server exited with code ${code}`);
    serverProcess = null;
  });

  // Wait for server to be ready (model loading can take a while)
  const baseUrl = `http://localhost:${port}`;
  for (let i = 0; i < 120; i++) {
    await new Promise((r) => setTimeout(r, 1000));
    try {
      const res = await fetch(`${baseUrl}/health`);
      if (res.ok) {
        const health = await res.json() as { loaded?: boolean };
        if (health.loaded) {
          log.info(`Privacy filter server ready on port ${port}`);
          return proc;
        }
      }
    } catch {
      // Server not ready yet
    }
  }
  throw new Error("Server failed to start within 120 seconds");
}

async function checkServerRunning(baseUrl: string): Promise<boolean> {
  try {
    const res = await fetch(`${baseUrl}/health`);
    return res.ok;
  } catch {
    return false;
  }
}

function toToolResult(data: unknown): ToolResult {
  return { content: [{ type: "text", text: JSON.stringify(data, null, 2) }] };
}

export default function register(api: PluginApi) {
  const port = api.config.port || 9378;
  const baseUrl = `http://localhost:${port}`;
  const autoStart = api.config.autoStart !== false;
  const pluginDir = getPluginDir();

  if (autoStart) {
    (async () => {
      const alreadyRunning = await checkServerRunning(baseUrl);
      if (alreadyRunning) {
        api.log?.info?.(`Privacy filter server already running at ${baseUrl}`);
      } else {
        try {
          serverProcess = await startServer(pluginDir, port, api.log);
        } catch (err) {
          api.log?.error?.(`Failed to auto-start server: ${(err as Error).message}`);
        }
      }
    })();
  }

  // Main tool: deidentify
  api.registerTool((_ctx: ToolContext) => ({
    name: "deidentify",
    description:
      "HIPAA-compliant de-identification. Strips PII/PHI from clinical text using OpenAI's Privacy Filter model (runs locally — data never leaves the machine). Returns de-identified text safe to send to cloud LLMs, plus a replacement map for re-identification. Supports DOB→age conversion. Use this BEFORE sending any patient data to external AI services.",
    parameters: {
      type: "object",
      properties: {
        text: {
          type: "string",
          description: "The text containing potential PII/PHI to de-identify",
        },
        dob: {
          type: "string",
          description: "Patient date of birth (MM/DD/YYYY or YYYY-MM-DD) — will be converted to age and stripped",
        },
        age: {
          type: "number",
          description: "Patient age (if DOB not available). Ages 90+ are capped to '90+' per HIPAA Safe Harbor",
        },
      },
      required: ["text"],
    },
    async execute(_id, params) {
      const { text, dob, age } = params as { text: string; dob?: string; age?: number };

      try {
        const res = await fetch(`${baseUrl}/deidentify`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, dob, age }),
        });

        if (!res.ok) {
          const err = await res.text();
          throw new Error(`Server error ${res.status}: ${err}`);
        }

        return toToolResult(await res.json());
      } catch (err) {
        // If server isn't running, try to start it
        if (!await checkServerRunning(baseUrl)) {
          return toToolResult({
            error: "Privacy filter server not running. Start it with: openclaw privacy-filter start",
            hint: "The server needs to load the model (~1.5GB) on first start.",
          });
        }
        throw err;
      }
    },
  }));

  // Command: privacy-filter start/stop/status
  api.registerCommand({
    name: "privacy-filter",
    description: "Privacy filter server control (status, start, stop)",
    handler: async (args) => {
      const sub = args[0] || "status";
      switch (sub) {
        case "status":
          try {
            const res = await fetch(`${baseUrl}/health`);
            const health = await res.json();
            api.log?.info?.(`Privacy filter at ${baseUrl}: ${JSON.stringify(health)}`);
          } catch {
            api.log?.error?.(`Privacy filter at ${baseUrl}: not reachable`);
          }
          break;
        case "start":
          if (serverProcess || await checkServerRunning(baseUrl)) {
            api.log?.info?.("Privacy filter server already running");
            return;
          }
          try {
            serverProcess = await startServer(pluginDir, port, api.log);
          } catch (err) {
            api.log?.error?.(`Failed to start: ${(err as Error).message}`);
          }
          break;
        case "stop":
          if (serverProcess) {
            serverProcess.kill();
            serverProcess = null;
            api.log?.info?.("Stopped privacy filter server");
          } else {
            api.log?.info?.("No managed server process running");
          }
          break;
        default:
          api.log?.error?.(`Unknown: ${sub}. Use: status, start, stop`);
      }
    },
  });

  // Health check
  if (api.registerHealthCheck) {
    api.registerHealthCheck("privacy-filter", async () => {
      try {
        const res = await fetch(`${baseUrl}/health`);
        const health = await res.json() as { status: string; loaded?: boolean };
        return {
          status: "ok",
          message: `Model ${health.loaded ? "loaded" : "loading"}`,
          details: { url: baseUrl, ...health, managed: serverProcess !== null },
        };
      } catch {
        return {
          status: serverProcess ? "warn" : "error",
          message: serverProcess ? "Server starting..." : `Not reachable at ${baseUrl}`,
          details: { url: baseUrl, managed: serverProcess !== null, hint: "Run: openclaw privacy-filter start" },
        };
      }
    });
  }

  // CLI subcommands
  if (api.registerCli) {
    api.registerCli(
      ({ program }) => {
        const pf = program.command("privacy-filter").description("HIPAA de-identification tool");

        pf.command("status").description("Show server status").action(async () => {
          try {
            const res = await fetch(`${baseUrl}/health`);
            const health = await res.json() as Record<string, unknown>;
            console.log(`Privacy filter: ${health.status}`);
            console.log(`  URL: ${baseUrl}`);
            console.log(`  Model loaded: ${health.loaded}`);
            console.log(`  Managed: ${serverProcess !== null}`);
          } catch {
            console.log("Privacy filter: not reachable");
            console.log(`  URL: ${baseUrl}`);
            console.log("  Hint: Run 'openclaw privacy-filter start'");
          }
        });

        pf.command("start").description("Start the privacy filter server").action(async () => {
          if (serverProcess || await checkServerRunning(baseUrl)) {
            console.log("Privacy filter server already running");
            return;
          }
          console.log(`Starting privacy filter on port ${port} (loading model, may take a moment)...`);
          try {
            serverProcess = await startServer(pluginDir, port, api.log);
            console.log(`Privacy filter ready at ${baseUrl}`);
          } catch (err) {
            console.error(`Failed: ${(err as Error).message}`);
            process.exit(1);
          }
        });

        pf.command("stop").description("Stop the server").action(async () => {
          if (serverProcess) {
            serverProcess.kill();
            serverProcess = null;
            console.log("Stopped privacy filter server");
          } else {
            console.log("No managed server process running");
          }
        });
      },
      { commands: ["privacy-filter"] }
    );
  }
}
