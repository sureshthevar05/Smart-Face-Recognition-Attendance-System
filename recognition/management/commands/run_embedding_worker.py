import time

from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Process approved student registrations in FaceEmbeddingQueue to generate ArcFace embeddings."

    def add_arguments(self, parser):
        parser.add_argument(
            "--once",
            action="store_true",
            help="Process all currently PENDING jobs and exit.",
        )
        parser.add_argument(
            "--poll-interval",
            type=float,
            default=2.0,
            help="Seconds to sleep between queue checks in daemon mode (default: 2.0).",
        )

    def handle(self, *args, **options):
        # Lazy import avoids preloading ONNX models during management command discovery
        from recognition.async_tasks import claim_next_embedding_job, process_embedding_queue_job

        run_once = options["once"]
        poll_interval = options["poll_interval"]

        self.stdout.write(self.style.SUCCESS("Starting HSFAS embedding queue worker..."))

        while True:
            job = claim_next_embedding_job()
            if job is not None:
                student = job.student
                self.stdout.write(
                    f"Processing job #{job.id} for {student.roll_number} ({student.full_name})..."
                )
                ok, info = process_embedding_queue_job(job.id)
                if ok:
                    self.stdout.write(
                        self.style.SUCCESS(f"Completed job #{job.id} for {student.roll_number}.")
                    )
                    if info:
                        self.stdout.write(self.style.WARNING(f"  Duplicate warning: {info}"))
                else:
                    self.stderr.write(
                        self.style.ERROR(f"Failed job #{job.id} for {student.roll_number}: {info}")
                    )
                continue

            if run_once:
                self.stdout.write(self.style.SUCCESS("Queue empty (--once complete)."))
                break

            time.sleep(poll_interval)
