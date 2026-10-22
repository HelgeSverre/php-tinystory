<?php

declare(strict_types=1);

namespace TinyStory\Commands;

use Symfony\Component\Console\Attribute\Argument;
use Symfony\Component\Console\Attribute\AsCommand;
use Symfony\Component\Console\Attribute\Option;
use Symfony\Component\Console\Output\OutputInterface;
use TinyStory\Support\Console;
use TinyStory\Tensor\BackendKind;
use TinyStory\Training\StartTraining;

#[AsCommand(name: 'train', description: 'Train, resume exactly, or fine-tune a checkpoint into a new run.')]
final readonly class TrainCommand
{
    public function __construct(private StartTraining $start = new StartTraining) {}

    public function __invoke(
        OutputInterface $output,
        #[Argument(description: 'Run directory for metrics, samples, and checkpoints.')]
        string $run,
        #[Option(description: 'Model and training JSON configuration (new runs).')]
        string $config = 'config/stories.json',
        #[Option(description: 'Prepared dataset; resume defaults to its saved path.')]
        ?string $data = null,
        #[Option(description: 'Tensor implementation.')]
        BackendKind $backend = BackendKind::Native,
        #[Option(description: 'Resume weights, optimizer, RNG, and schedule together.')]
        ?string $resume = null,
        #[Option(description: 'Initialize from checkpoint weights and tokenizer with a fresh optimizer and schedule.')]
        ?string $initialize = null,
        #[Option(description: 'Override schedule length for a new run.')]
        ?int $steps = null,
        #[Option(description: 'Stop and checkpoint after additional updates; 0 runs the schedule.')]
        int $stopAfter = 0,
    ): int {
        if ($stopAfter < 0) {
            throw new \InvalidArgumentException('stop-after must be non-negative.');
        }
        $report = static function (array $event) use ($output): void {
            if ($event['event'] !== 'train' || $event['step'] % 10 === 0 || $event['step'] < 3) {
                Console::log($output, json_encode($event, JSON_THROW_ON_ERROR));
            }
        };
        $trainer = ($this->start)($run, $config, $data, $backend, $resume, $initialize, $steps, $report);
        if (extension_loaded('pcntl')) {
            pcntl_async_signals(true);
            foreach ([SIGINT, SIGTERM] as $signal) {
                pcntl_signal($signal, static function () use ($trainer, $output): void {
                    Console::log($output, 'Stopping after the current update and saving a resumable checkpoint.');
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
