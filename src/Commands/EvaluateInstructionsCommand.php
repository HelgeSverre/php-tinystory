<?php

declare(strict_types=1);

namespace TinyStory\Commands;

use Symfony\Component\Console\Attribute\Argument;
use Symfony\Component\Console\Attribute\AsCommand;
use Symfony\Component\Console\Attribute\Option;
use Symfony\Component\Console\Output\OutputInterface;
use TinyStory\Evaluation\InstructionEvaluation;
use TinyStory\Tensor\BackendKind;

#[AsCommand(name: 'evaluate:instructions', description: 'Generate from held-out briefs and report literal word/sentence adherence with every output.')]
final readonly class EvaluateInstructionsCommand
{
    public function __construct(private InstructionEvaluation $evaluation = new InstructionEvaluation) {}

    public function __invoke(
        OutputInterface $output,
        #[Argument(description: 'Checkpoint or run directory.')]
        string $checkpoint,
        #[Option(description: 'Prepared instruction dataset.')]
        ?string $data = null,
        #[Option(description: 'Dataset split; reserve test for final comparisons.')]
        string $split = 'test',
        #[Option(description: 'Number of briefs selected deterministically by content hash.')]
        int $limit = 64,
        #[Option(description: 'Maximum new tokens per completion.')]
        int $tokens = 192,
        #[Option(description: 'Temperature; zero selects greedy generation.')]
        float $temperature = 0.5,
        #[Option(description: 'First sampling seed.')]
        int $seed = 9000,
        #[Option(description: 'Tensor implementation.')]
        BackendKind $backend = BackendKind::Native,
    ): int {
        if ($data === null) {
            throw new \InvalidArgumentException('Specify the prepared instruction dataset with --data.');
        }
        $result = $this->evaluation->run($checkpoint, $data, $split, $limit, $tokens, $temperature, $seed, $backend);
        $output->writeln(json_encode($result, JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE | JSON_INVALID_UTF8_SUBSTITUTE | JSON_THROW_ON_ERROR), OutputInterface::OUTPUT_RAW);

        return 0;
    }
}
