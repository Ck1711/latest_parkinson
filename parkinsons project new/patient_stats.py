import sys
import os
# Ensure project root is in path
ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.append(ROOT)
from audit_spiral_dataset import collect_images
from collections import Counter

records = collect_images()
counts = Counter(r.patient_id for r in records)
# Remove 'unknown' if any
if 'unknown' in counts:
    del counts['unknown']

total_patients = len(counts)
imgs_per_patient = list(counts.values())
print(f'Total patients: {total_patients}')
print(f'Min images per patient: {min(imgs_per_patient)}')
print(f'Max images per patient: {max(imgs_per_patient)}')
print(f'Avg images per patient: {sum(imgs_per_patient)/total_patients:.2f}')
# Median
sorted_counts = sorted(imgs_per_patient)
mid = total_patients // 2
if total_patients % 2 == 0:
    median = (sorted_counts[mid-1] + sorted_counts[mid]) / 2
else:
    median = sorted_counts[mid]
print(f'Median images per patient: {median}')
print('Top 10 patients by image count:')
for pid, cnt in counts.most_common(10):
    print(f'  {pid}: {cnt}')
