<?php

declare(strict_types=1);

namespace TinyStory\Console;

use Symfony\Component\Console\Application;
use Symfony\Component\Console\Output\ConsoleOutputInterface;
use Symfony\Component\Console\Output\OutputInterface;

final class Console
{
    public static function application(): Application
    {
        $app = new Application('php-tinystory', '0.1.0');
        foreach ([new DoctorCommand, new DownloadCommand, new PrepareCommand, new TrainCommand, new SampleCommand, new EvaluateCommand] as $command) {
            $app->addCommand($command);
        }

        return $app;
    }

    public static function log(OutputInterface $output, string $message): void
    {
        $error = $output instanceof ConsoleOutputInterface ? $output->getErrorOutput() : $output;
        $error->writeln($message, OutputInterface::OUTPUT_RAW);
    }

    public static function checkpoint(string $path): string
    {
        if (is_file("$path/latest.json")) {
            return json_decode(file_get_contents("$path/latest.json"), true, flags: JSON_THROW_ON_ERROR)['checkpoint'];
        }

        return $path;
    }
}
