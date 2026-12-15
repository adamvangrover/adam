import financeMacroJson from "@cartridges/finance-macro.json";
import type { CartridgeConfig } from "./schema";

export const FINANCE_MACRO_CARTRIDGE: CartridgeConfig =
  financeMacroJson as CartridgeConfig;
