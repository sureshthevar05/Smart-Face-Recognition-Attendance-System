import os
import sys
import time
import glob
import json
import argparse
import threading
import numpy as np
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor

import django

# Setup Django environment
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BACKEND_DIR)
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'FaceRecognition.settings')
django.setup()

import psutil
from django.test import Client
from rest_framework_simplejwt.tokens import RefreshToken
from recognition.models import Timetable, AttendanceSession, Faculty


class SystemResourceMonitor(threading.Thread):
    """Monitors CPU and RAM consumption every 500ms while simulation runs."""
    def __init__(self, interval_sec=0.5):
        super().__init__()
        self.interval_sec = interval_sec
        self.running = True
        self.cpu_history = []
        self.per_cpu_history = []
        self.ram_history_mb = []
        self.process = psutil.Process(os.getpid())

    def run(self):
        # Prime psutil cpu measurement
        psutil.cpu_percent(interval=None)
        psutil.cpu_percent(percpu=True)
        while self.running:
            try:
                cpu = psutil.cpu_percent(interval=None)
                per_cpu = psutil.cpu_percent(percpu=True)
                ram_mb = self.process.memory_info().rss / (1024 * 1024)
                
                self.cpu_history.append(cpu)
                self.per_cpu_history.append(per_cpu)
                self.ram_history_mb.append(ram_mb)
            except Exception:
                pass
            time.sleep(self.interval_sec)

    def stop(self):
        self.running = False


def simulate_single_classroom(
    class_id: int,
    client: Client,
    auth_headers: dict,
    slot: Timetable,
    test_date: str,
    image_paths: list,
    barrier: threading.Barrier,
    results_dict: dict
):
    """Simulates a single classroom faculty uploading 4 images and polling for completion."""
    # Wait for all threads to line up so all 40 requests burst at the exact same millisecond
    barrier.wait()
    t_start = time.perf_counter()

    try:
        # Open the image files for upload
        file_handles = []
        for p in image_paths:
            file_handles.append(open(p, 'rb'))

        post_data = {
            'timetable_slot_id': slot.id,
            'date': test_date,
            'threshold': 0.45,
            'images': file_handles
        }

        # 1. Ingestion POST request
        resp = client.post('/api/attendance/?async=true', post_data, **auth_headers)
        t_ingest = time.perf_counter() - t_start

        # Close open file handles
        for fh in file_handles:
            try:
                fh.close()
            except Exception:
                pass

        if resp.status_code not in (200, 202):
            results_dict[class_id] = {
                'success': False,
                'status_code': resp.status_code,
                'error': f"Ingestion failed: {resp.content.decode('utf-8', errors='ignore')}",
                'ingest_time_sec': t_ingest,
                'total_time_sec': t_ingest,
            }
            return

        resp_data = resp.json()
        session_id = resp_data.get('session_id')
        if not session_id:
            results_dict[class_id] = {
                'success': False,
                'error': 'No session_id in response',
                'ingest_time_sec': t_ingest,
                'total_time_sec': t_ingest,
            }
            return

        # 2. Polling Loop
        poll_count = 0
        final_summary = None
        while True:
            time.sleep(1.0)
            poll_count += 1
            poll_resp = client.get(f'/api/attendance/status/{session_id}/', **auth_headers)
            if poll_resp.status_code == 200:
                poll_data = poll_resp.json()
                st = poll_data.get('status')
                if st == 'Completed':
                    final_summary = poll_data.get('summary')
                    break
                elif st == 'Failed':
                    results_dict[class_id] = {
                        'success': False,
                        'session_id': session_id,
                        'error': poll_data.get('error', 'Unknown failure in worker'),
                        'ingest_time_sec': t_ingest,
                        'total_time_sec': time.perf_counter() - t_start,
                        'polls': poll_count
                    }
                    return
            # Safety timeout (180 seconds max)
            if time.perf_counter() - t_start > 180:
                results_dict[class_id] = {
                    'success': False,
                    'session_id': session_id,
                    'error': 'Polling timed out after 180s',
                    'ingest_time_sec': t_ingest,
                    'total_time_sec': time.perf_counter() - t_start,
                    'polls': poll_count
                }
                return

        t_total = time.perf_counter() - t_start
        results_dict[class_id] = {
            'success': True,
            'session_id': session_id,
            'ingest_time_sec': round(t_ingest, 3),
            'total_time_sec': round(t_total, 2),
            'polls': poll_count,
            'summary': final_summary
        }

    except Exception as ex:
        results_dict[class_id] = {
            'success': False,
            'error': str(ex),
            'total_time_sec': round(time.perf_counter() - t_start, 2)
        }


def run_benchmark(num_classrooms: int = 40, images_per_class: int = 4):
    print("=" * 75)
    print(f"HSFAS WORKLOAD SIMULATOR: {num_classrooms} CONCURRENT CLASSROOMS")
    print(f"Total Images in Wave: {num_classrooms * images_per_class} ({images_per_class} images/classroom)")
    print(f"CPU Physical / Logical Cores: {psutil.cpu_count(logical=False)} / {psutil.cpu_count(logical=True)}")
    print("=" * 75)

    # 1. Prepare Faculty Auth
    faculty = Faculty.objects.filter(user__isnull=False).first()
    if not faculty or not faculty.user:
        print("ERROR: No faculty user found in database.")
        sys.exit(1)

    token = str(RefreshToken.for_user(faculty.user).access_token)
    auth_headers = {'HTTP_AUTHORIZATION': f'Bearer {token}'}
    print(f"Authenticated as Faculty: {faculty.full_name} ({faculty.user.username})")

    # 2. Select Sample Images
    img_candidates = glob.glob(os.path.join(BACKEND_DIR, "media", "attendance_results", "*.jpg"))
    if len(img_candidates) < images_per_class:
        print(f"ERROR: Found {len(img_candidates)} images in media/attendance_results, need at least {images_per_class}.")
        sys.exit(1)

    sample_images = img_candidates[:images_per_class]
    print(f"Sample images selected ({len(sample_images)}):")
    for img in sample_images:
        print(f"  - {os.path.basename(img)} ({os.path.getsize(img) // 1024} KB)")

    # 3. Select Timetable Slots (Distribute across real slots with matching days)
    all_slots = list(Timetable.objects.all())
    if not all_slots:
        print("ERROR: No timetable slots in database.")
        sys.exit(1)
    print(f"Loaded {len(all_slots)} timetable slots for load distribution.")

    day_name_to_offset = {
        'Monday': 0, 'Tuesday': 1, 'Wednesday': 2,
        'Thursday': 3, 'Friday': 4, 'Saturday': 5, 'Sunday': 6
    }
    base_monday = datetime(2026, 8, 3) # Reference Monday

    # 4. Initialize Monitoring & Synchronization
    monitor = SystemResourceMonitor(interval_sec=0.25)
    monitor.start()

    barrier = threading.Barrier(num_classrooms)
    results = {}
    threads = []

    print(f"\nLaunching {num_classrooms} concurrent simulated faculty threads...")

    t_burst_start = time.perf_counter()

    for i in range(num_classrooms):
        slot = all_slots[i % len(all_slots)]
        day_offset = day_name_to_offset.get(slot.day_of_week, 0)
        week_offset = i // len(all_slots)
        class_date = base_monday + timedelta(days=day_offset, weeks=week_offset)
        class_date_str = class_date.strftime("%Y-%m-%d")

        client = Client()
        t = threading.Thread(
            target=simulate_single_classroom,
            args=(i + 1, client, auth_headers, slot, class_date_str, sample_images, barrier, results)
        )
        threads.append(t)
        t.start()

    # Wait for all simulated classrooms to finish
    for t in threads:
        t.join()

    t_burst_total = time.perf_counter() - t_burst_start
    monitor.stop()
    monitor.join()

    print("\n" + "=" * 75)
    print("BENCHMARK EXECUTION RESULTS & HARDWARE TELEMETRY")
    print("=" * 75)

    success_count = sum(1 for r in results.values() if r.get('success'))
    fail_count = num_classrooms - success_count

    ingest_times = [r['ingest_time_sec'] for r in results.values() if 'ingest_time_sec' in r]
    total_times = [r['total_time_sec'] for r in results.values() if r.get('success')]

    print(f"Status: {success_count}/{num_classrooms} Classrooms Successfully Processed ({fail_count} Failed)")
    print(f"Overall Queue Drain Time: {t_burst_total:.2f} seconds")

    if ingest_times:
        print(f"Ingestion (HTTP 202) Acknowledgment:")
        print(f"  - Average: {np.mean(ingest_times):.3f}s")
        print(f"  - P50 (Median): {np.percentile(ingest_times, 50):.3f}s")
        print(f"  - P90: {np.percentile(ingest_times, 90):.3f}s")
        print(f"  - P99: {np.percentile(ingest_times, 99):.3f}s")

    if total_times:
        print(f"Total Classroom Completion Latency:")
        print(f"  - Fastest Class: {min(total_times):.2f}s")
        print(f"  - Slowest Class: {max(total_times):.2f}s")
        print(f"  - Average Completion Time: {np.mean(total_times):.2f}s")
        print(f"  - P50 (Median): {np.percentile(total_times, 50):.2f}s")
        print(f"  - P90: {np.percentile(total_times, 90):.2f}s")
        print(f"  - P99: {np.percentile(total_times, 99):.2f}s")

    # Throughput
    total_processed_images = success_count * images_per_class
    img_per_sec = total_processed_images / t_burst_total if t_burst_total > 0 else 0
    print(f"Throughput:")
    print(f"  - {img_per_sec:.2f} images / second")
    print(f"  - {(success_count / (t_burst_total / 60)):.1f} classroom roll calls / minute")

    # Hardware Telemetry
    if monitor.cpu_history:
        avg_cpu = np.mean(monitor.cpu_history)
        peak_cpu = max(monitor.cpu_history)
        peak_ram_mb = max(monitor.ram_history_mb)
        print(f"Hardware Utilization:")
        print(f"  - Average CPU Load: {avg_cpu:.1f}%")
        print(f"  - Peak CPU Load: {peak_cpu:.1f}%")
        print(f"  - Peak Process RAM: {peak_ram_mb:.1f} MB ({(peak_ram_mb / 1024):.2f} GB)")

    # Save summary report to JSON
    report_data = {
        'timestamp': datetime.now().isoformat(),
        'num_classrooms': num_classrooms,
        'images_per_class': images_per_class,
        'total_images': num_classrooms * images_per_class,
        'queue_drain_time_sec': round(t_burst_total, 2),
        'success_rate_pct': round((success_count / num_classrooms) * 100, 1),
        'ingest_latency_p50_sec': round(float(np.percentile(ingest_times, 50)), 3) if ingest_times else None,
        'ingest_latency_p90_sec': round(float(np.percentile(ingest_times, 90)), 3) if ingest_times else None,
        'session_latency_p50_sec': round(float(np.percentile(total_times, 50)), 2) if total_times else None,
        'session_latency_p90_sec': round(float(np.percentile(total_times, 90)), 2) if total_times else None,
        'peak_cpu_percent': round(float(max(monitor.cpu_history)), 1) if monitor.cpu_history else None,
        'peak_ram_mb': round(float(max(monitor.ram_history_mb)), 1) if monitor.ram_history_mb else None,
        'per_classroom_results': results
    }

    out_json = os.path.join(BACKEND_DIR, "benchmark_workload_results.json")
    with open(out_json, "w") as f:
        json.dump(report_data, f, indent=2)

    print(f"\nDetailed benchmark metrics saved to: {out_json}")
    print("=" * 75)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="HSFAS Workload Simulator")
    parser.add_argument('--classes', type=int, default=10, help="Number of concurrent classrooms (e.g. 5, 10, 20, 40)")
    parser.add_argument('--images', type=int, default=4, help="Images uploaded per classroom (default: 4)")
    args = parser.parse_args()

    run_benchmark(num_classrooms=args.classes, images_per_class=args.images)
