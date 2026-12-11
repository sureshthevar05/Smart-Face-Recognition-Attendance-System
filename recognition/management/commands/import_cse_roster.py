import csv
import os

from django.core.management.base import BaseCommand, CommandError

from recognition.models import ExpectedStudent


class Command(BaseCommand):
    help = "Bulk import ExpectedStudent master roster from a CSV file (roll_number,full_name,email,year,section[,department])."

    def add_arguments(self, parser):
        parser.add_argument("csv_path", type=str, help="Path to the student roster CSV file.")

    def handle(self, *args, **options):
        csv_path = options["csv_path"]
        if not os.path.isfile(csv_path):
            raise CommandError(f"CSV file not found: {csv_path}")

        created_count = 0
        updated_count = 0
        skipped_count = 0

        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                roll = str(row.get("roll_number", "")).strip().upper()
                name = str(row.get("full_name", "")).strip()
                email = str(row.get("email", "")).strip().lower()
                dept = str(row.get("department", "CSE")).strip().upper() or "CSE"
                year = str(row.get("year", "")).strip()
                sec = str(row.get("section", "")).strip().upper()

                if not all([roll, name, email, year, sec]):
                    skipped_count += 1
                    continue

                _, created = ExpectedStudent.objects.update_or_create(
                    roll_number=roll,
                    defaults={
                        "full_name": name,
                        "email": email,
                        "department": dept,
                        "year": year,
                        "section": sec,
                    },
                )
                if created:
                    created_count += 1
                else:
                    updated_count += 1

        self.stdout.write(
            self.style.SUCCESS(
                f"Roster import complete: {created_count} created, {updated_count} updated, {skipped_count} skipped."
            )
        )
