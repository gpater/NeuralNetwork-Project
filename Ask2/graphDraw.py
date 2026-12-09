import matplotlib.pyplot as plt

points, centers = [], []
section = None

with open("results.txt", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        if line == "# points":
            section = points
            continue
        if line == "# centers":
            section = centers
            continue
        if section is None:
            continue  # αγνόησε γραμμές πριν από την πρώτη επικεφαλίδα
        x, y = map(float, line.split())
        section.append((x, y))

px = [p[0] for p in points]
py = [p[1] for p in points]
cx = [c[0] for c in centers]
cy = [c[1] for c in centers]

print("Σημεία:", len(points), "Κέντρα:", len(centers))

plt.figure(figsize=(8, 6))
plt.scatter(px, py, marker="+", color="blue", label="Σημεία")
plt.scatter(cx, cy, marker="*", s=300, color="red", label="Κέντρα")
plt.title("K-means, M = 9")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("clusters_M9.png", dpi=150)
plt.show()
