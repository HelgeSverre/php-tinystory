<?php

declare(strict_types=1);

namespace TinyStory\Support;

use Symfony\Component\Console\Output\ConsoleOutputInterface;
use Symfony\Component\Console\Output\OutputInterface;

final class Console
{
    public static function log(OutputInterface $output, string $message): void
    {
        $error = $output instanceof ConsoleOutputInterface ? $output->getErrorOutput() : $output;
        $error->writeln($message, OutputInterface::OUTPUT_RAW);
    }
}
