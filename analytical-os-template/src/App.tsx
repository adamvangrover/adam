import React from "react";
import { useAnalyticalStore } from "./core/store";
import { CommandPalette } from "./shell/CommandPalette";
import { FloatingHud } from "./shell/FloatingHud";
import { KpiRibbon } from "./shell/KpiRibbon";
import { StatusBar } from "./shell/StatusBar";
import { TopChrome } from "./shell/TopChrome";
import { ArsenalOracleModule } from "./modules/ArsenalOracleModule";
import { ArtifactStudioModule } from "./modules/ArtifactStudioModule";
import { NeuralIdeModule } from "./modules/NeuralIdeModule";
import { ScenarioLabModule } from "./modules/ScenarioLabModule";
import { TimeMachineModule } from "./modules/TimeMachineModule";

export const App: React.FC = () => {
  const workspace = useAnalyticalStore((s) => s.workspace);

  return (
    <div className="min-h-screen pb-14">
      <TopChrome />
      <KpiRibbon />
      <main className="mx-auto max-w-7xl px-4 pb-8">
        {workspace === "ide" && <NeuralIdeModule />}
        {workspace === "scenario" && <ScenarioLabModule />}
        {workspace === "arsenal" && <ArsenalOracleModule />}
        {workspace === "timemachine" && <TimeMachineModule />}
        {workspace === "artifacts" && <ArtifactStudioModule />}
      </main>
      <FloatingHud />
      <StatusBar />
      <CommandPalette />
    </div>
  );
};

export default App;
