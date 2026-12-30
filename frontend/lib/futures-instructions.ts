export type ControlEndpoint = "start" | "stop" | "restart" | "close-position" | "suggest-trade" | "update-sl" | "update-tp";
export type ControlAction = "start" | "stop" | "restart" | "close_position" | "suggest_trade" | "update_sl" | "update_tp";

export type CommandStatus = {
  command_id: string;
  action: ControlAction;
  status: string;
  message?: string;
  confirmation_expired?: boolean;
};

type OfficeClient = {
  submit: (endpoint: ControlEndpoint) => Promise<CommandStatus>;
  read: (id: string) => Promise<CommandStatus>;
  report: (receipt: CommandStatus) => void;
  wait: () => Promise<void>;
};

async function followCommand(queued: CommandStatus, client: OfficeClient) {
  const deadline = Date.now() + 30000;
  for (let attempt = 0; attempt < 15 && Date.now() < deadline; attempt++) {
    await client.wait();
    try {
      const result = await client.read(queued.command_id);
      if (result.command_id !== queued.command_id || result.action !== queued.action) continue;
      if (result.confirmation_expired) break;
      if (result.status === "completed" || result.status === "failed") {
        client.report(result);
        return;
      }
    } catch {
      // Only status reads are safe to repeat.
    }
  }
  client.report({ ...queued, status: "unknown", message: "I couldn't confirm the result. Check the Ledger before retrying." });
}

export async function sendInstruction(endpoint: ControlEndpoint, closeFloor: boolean, client: OfficeClient) {
  const steps: ControlEndpoint[] = closeFloor ? ["close-position", "stop"] : [endpoint];
  const confirmations: Promise<void>[] = [];
  for (const step of steps) {
    let queued: CommandStatus;
    try {
      queued = await client.submit(step);
      if (!queued.command_id || queued.action !== step.replaceAll("-", "_")) throw new Error("Invalid receipt");
    } catch {
      const skipped = closeFloor && step === "close-position" ? " The pause was not sent. New entries may still be enabled." : "";
      client.report({
        command_id: `unconfirmed-${step}-${Date.now()}`,
        action: step.replaceAll("-", "_") as ControlAction,
        status: "unknown",
        message: `I can't verify whether your instruction went through.${skipped} Check the Ledger before retrying.`,
      });
      break;
    }
    client.report(queued);
    // Pause new entries without waiting for the exchange to fill a close.
    confirmations.push(followCommand(queued, client));
  }
  await Promise.all(confirmations);
}
