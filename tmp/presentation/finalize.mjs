import { finalizePresentation } from '/Users/rliu/.codex/plugins/cache/openai-primary-runtime/presentations/26.1119.11507/skills/presentations/container_tools/artifact_tool_utils.mjs';

const root = '/Users/rliu/Desktop/CS 260D Fall 2026/Final Project';
const skill = '/Users/rliu/.codex/plugins/cache/openai-primary-runtime/presentations/26.1119.11507/skills/presentations';
const result = await finalizePresentation({
  workspaceDir: root,
  candidatePath: `${root}/tmp/presentation/candidate.pptx`,
  finalPath: `${root}/output/presentation/multiple_shortcuts_project.pptx`,
  pythonExecutable: '/Users/rliu/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',
  integrityValidatorPath: `${skill}/container_tools/inspect_presentation_package_integrity.py`,
  layoutValidatorPath: `${skill}/container_tools/inspect_presentation_layout_geometry.py`,
  layoutArgs: ['--expected-slide-size-emu', '12192000,6858000', '--validate-heading-fit'],
  requiredNativeChartOwnerSlides: [5, 8, 9, 10],
  materializeLiteralChartWorkbooks: true,
  verifyArtifactToolImport: true,
  receiptPath: `${root}/tmp/presentation/validation.json`,
});
console.log(JSON.stringify(result, null, 2));
