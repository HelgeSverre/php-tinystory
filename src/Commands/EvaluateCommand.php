<?php

declare(strict_types=1);

namespace TinyStory\Commands;

use Symfony\Component\Console\Attribute\Argument;
use Symfony\Component\Console\Attribute\AsCommand;
use Symfony\Component\Console\Attribute\Option;
use Symfony\Component\Console\Output\OutputInterface;
use TinyStory\Data\PreparedDataset;
use TinyStory\Tensor\BackendKind;
use TinyStory\Training\Checkpoint;
use TinyStory\Training\Trainer;

#[AsCommand(name: 'evaluate', description: 'Measure mean token loss on deterministic validation windows.')]
final class EvaluateCommand
{
    public function __invoke(
        OutputInterface $output,
        #[Argument(description: 'Checkpoint or run directory.')]
        string $checkpoint,
        #[Option(description: 'Prepared dataset; defaults to the checkpoint dataset.')]
        ?string $data = null,
        #[Option(description: 'Tensor implementation.')]
        BackendKind $backend = BackendKind::Native,
        #[Option(description: 'Validation windows per batch.')]
        int $batch = 8,
        #[Option(description: 'Number of fixed validation batches.')]
        int $batches = 32,
        #[Option(description: 'Prepared split to evaluate; test is reserved for final assessment.')]
        string $split = 'validation',
    ): int {
        if (min($batch, $batches) < 1) {
            throw new \InvalidArgumentException('batch and batches must be positive.');
        }
        [$model, , $tokenizer, $saved] = Checkpoint::load(Checkpoint::resolve($checkpoint), $backend->create(), withOptimizer: false);
        $data ??= $saved['data_directory'];
        $prepared = new PreparedDataset($data, $tokenizer);
        $metrics = Trainer::validationMetrics($model, $prepared->split($split, $model->config->context), $batch, $batches);
        $output->writeln(json_encode(['split' => $split] + $metrics, JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR));

        return 0;
    }
}
