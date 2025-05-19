from file_manager import FileManager

url = "https://www.aviz.fr/nyc-taxi/"
extension = "csv.bz2"

fm = FileManager(url, extension)
count_csv = fm.count_files()
csv_files = fm.list_files()

print(f'\nNumber of files with "{extension}" extension in "{url}" url is: {count_csv}\n')
print(f'Files available at "{url}" with "{extension}" extension')
for file_name in csv_files:
    print(file_name)