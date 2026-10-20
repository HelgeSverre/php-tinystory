<?php

declare(strict_types=1);

namespace TinyStory\Console;

use RuntimeException;
use Symfony\Component\Console\Attribute\Argument;
use Symfony\Component\Console\Attribute\AsCommand;
use Symfony\Component\Console\Attribute\Option;
use Symfony\Component\Console\Output\OutputInterface;
use TinyStory\Data\Tokenizer;
use TinyStory\Model\Decoder;
use TinyStory\Model\ModelConfig;
use TinyStory\Support\Json;
use TinyStory\Tensor\BackendKind;
use TinyStory\Training\AdamW;
use TinyStory\Training\Checkpoint;
use TinyStory\Training\Random;
use TinyStory\Training\Trainer;
use TinyStory\Training\TrainingConfig;

#[AsCommand(name: 'train', description: 'Train from random weights, or resume weights, optimizer, and RNG together.')]
final class TrainCommand
{
    public function __invoke(
        OutputInterface $output,
        #[Argument(description: 'Run directory for metrics, samples, and checkpoints.')]
        string $run,
        #[Option(description: 'Model and training JSON configuration (fresh runs).')]
        string $config = 'config/stories.json',
        #[Option(description: 'Prepared data directory; on resume defaults to the saved path.')]
        ?string $data = null,
        #[Option(description: 'Tensor implementation.')]
        BackendKind $backend = BackendKind::Native,
        #[Option(description: 'Checkpoint directory, or run directory with latest.json.')]
        ?string $resume = null,
        #[Option(description: 'Override total schedule length for a fresh run.')]
        ?int $steps = null,
        #[Option(description: 'Stop and checkpoint after this many additional updates; 0 runs the schedule.')]
        int $stopAfter = 0,
    ): int {
        if ($stopAfter < 0 || ($steps !== null && $steps < 1)) {
            throw new RuntimeException('steps must be positive and stop-after non-negative.');
        }
        $driver = $backend->create();
        $expectedHash = null;
        if ($resume !== null) {
            if ($steps !== null) {
                throw new RuntimeException('Resume preserves the learning-rate schedule. Use --stop-after to limit this invocation.');
            }
            $resume = Console::checkpoint($resume);
            [$model, $optimizer, $tokenizer, $saved] = Checkpoint::load($resume, $driver);
            $settings = TrainingConfig::fromArray($saved['settings']);
            $random = new Random($saved['rng_state']);
            $data ??= $saved['data_directory'];
            $expectedHash = $saved['data_manifest_sha256'];
        } else {
            if (! is_file($config)) {
                throw new RuntimeException("Configuration not found: $config");
            }
            $definition = Json::read($config);
            $training = $definition['training'];
            if ($steps !== null) {
                $training['steps'] = $steps;
            }
            $settings = TrainingConfig::fromArray($training);
            $model = new Decoder(ModelConfig::fromArray($definition), $driver, seed: $settings->seed);
            $optimizer = new AdamW($model);
            $random = new Random($settings->seed);
            $data ??= 'data/stories-4096';
            if (! is_file("$data/tokenizer.json")) {
                throw new RuntimeException('Prepared tokenizer missing: run data:prepare first.');
            }
            $tokenizer = "$data/tokenizer.json"
                |> file_get_contents(...)
                |> Tokenizer::fromJson(...);
        }
        $report = static function (array $event) use ($output): void {
            if ($event['event'] !== 'train' || $event['step'] % 10 === 0 || $event['step'] < 3) {
                Console::log($output, json_encode($event, JSON_THROW_ON_ERROR));
            }
        };
        $trainer = new Trainer($model, $optimizer, $tokenizer, $settings, $random, $data, $run, $report, $expectedHash, $resume);
        if (extension_loaded('pcntl')) {
            pcntl_async_signals(true);
            foreach ([SIGINT, SIGTERM] as $signal) {
                pcntl_signal($signal, static function () use ($trainer, $output): void {
                    Console::log($output, 'Stopping after the current optimizer update and saving a resumable checkpoint.');
                    $trainer->requestStop();
                });
            }
        }
        try {
            $trainer->run($stopAfter);
        } finally {
            if (extension_loaded('pcntl')) {
                foreach ([SIGINT, SIGTERM] as $signal) {
                    pcntl_signal($signal, SIG_DFL);
                }
            }
        }

        return 0;
    }
}
