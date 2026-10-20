<?php

declare(strict_types=1);

namespace TinyStory\Console;

use Symfony\Component\Console\Attribute\Argument;
use Symfony\Component\Console\Attribute\AsCommand;
use Symfony\Component\Console\Attribute\Option;
use Symfony\Component\Console\Output\OutputInterface;
use TinyStory\Data\TokenDataset;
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
    ): int {
        if (min($batch, $batches) < 1) {
            throw new \InvalidArgumentException('batch and batches must be positive.');
        }
        [$model, , $tokenizer, $saved] = Checkpoint::load(Console::checkpoint($checkpoint), $backend->create(), withOptimizer: false);
        $data ??= $saved['data_directory'];
        $manifest = json_decode(file_get_contents("$data/manifest.json"), true, flags: JSON_THROW_ON_ERROR);
        if ($manifest['tokenizer_sha256'] !== $tokenizer->hash() || hash_file('sha256', "$data/validation.bin") !== $manifest['splits']['validation']['sha256']) {
            throw new \RuntimeException('Validation data or tokenizer integrity check failed.');
        }
        $loss = Trainer::validationLoss($model, new TokenDataset("$data/validation.bin"), $batch, $batches);
        $output->writeln(json_encode(['loss' => $loss, 'perplexity' => exp($loss), 'tokens' => $batch * $batches * $model->config->context], JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR));

        return 0;
    }
}
