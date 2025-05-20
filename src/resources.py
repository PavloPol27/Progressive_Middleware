import psutil

# Physical cores 
physical_cores = psutil.cpu_count(logical=False)
# Logical cores 
logical_cores = psutil.cpu_count(logical=True)

# RAM in bytes
virtual_memory = psutil.virtual_memory()
total_gb = virtual_memory.total / (1024**3)
available_gb = virtual_memory.available / (1024**3)

print(f"Physical CPU cores: {physical_cores}")
print(f"Logical CPU cores: {logical_cores}")

print(f"Total RAM: {total_gb:.2f} GB")
print(f"Available RAM: {available_gb:.2f} GB")