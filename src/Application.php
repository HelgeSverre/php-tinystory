<?php

declare(strict_types=1);

namespace TinyStory;

use Symfony\Component\Console\Application as ConsoleApplication;

/** Explicit composition root, inspired by Vapor CLI's Application / Commands layout. */
final class Application extends ConsoleApplication
{
    const string VERSION = '0.2.0';

    public function __construct()
    {
        parent::__construct('php-tinystory', self::VERSION);

        foreach ([
            new Commands\DoctorCommand,
            new Commands\DownloadCommand,
            new Commands\PrepareCommand,
            new Commands\TrainCommand,
            new Commands\SampleCommand,
            new Commands\EvaluateCommand,
            new Commands\EvaluateInstructionsCommand,
        ] as $command) {
            $this->addCommand($command);
        }
    }
}
