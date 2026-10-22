<?php

declare(strict_types=1);

namespace TinyStory\Commands;

use Symfony\Component\Console\Attribute\AsCommand;
use Symfony\Component\Console\Output\OutputInterface;
use TinyStory\Tensor\BackendKind;

#[AsCommand(name: 'doctor', description: 'Check PHP, extensions, and the native tensor library.')]
final class DoctorCommand
{
    public function __invoke(OutputInterface $output): int
    {
        $output->writeln('PHP '.PHP_VERSION.' ('.PHP_BINARY.')');
        $failed = false;
        foreach (['json', 'curl', 'sqlite3', 'ffi'] as $extension) {
            $loaded = extension_loaded($extension);
            $output->writeln("$extension: ".($loaded ? 'available' : 'missing'));
            $failed = $failed || ! $loaded;
        }
        try {
            $backend = BackendKind::Native->create();
            $a = $backend->fromArray([1, 2, 3, 4], [2, 2]);
            $actual = $backend->values($backend->matmul($a, $a));
            if ($actual !== [7.0, 10.0, 15.0, 22.0]) {
                throw new \RuntimeException('Native matrix smoke check returned incorrect values.');
            }
            $output->writeln('native: ABI and matrix multiplication verified');
        } catch (\Throwable $error) {
            $output->writeln('native: '.$error->getMessage(), OutputInterface::OUTPUT_RAW);
            $failed = true;
        }
        $output->writeln('graceful signals: '.(extension_loaded('pcntl') ? 'available' : 'unavailable (use --stop-after)'));

        return $failed ? 1 : 0;
    }
}
