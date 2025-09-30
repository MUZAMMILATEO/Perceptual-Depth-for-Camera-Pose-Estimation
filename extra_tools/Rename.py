import os
import argparse

def rename_images(directory):
    # List all files in the directory
    files = os.listdir(directory)

    # Sort files numerically
    files.sort(key=lambda x: int(x.split('.')[0]))
    # files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))

    # Rename files
    for i, filename in enumerate(files, start=0):
        # Generate the new filename with leading zeros
        new_filename = '{:010d}.png'.format(i)

        # Full path to the file
        src = os.path.join(directory, filename)
        dst = os.path.join(directory, new_filename)

        # Rename the file
        os.rename(src, dst)
        print(f"Renamed {filename} to {new_filename}")

def main():
    parser = argparse.ArgumentParser(description='Rename images in a directory.')
    parser.add_argument('directory', type=str, help='Path to the directory containing images')
    args = parser.parse_args()
    
    rename_images(args.directory)

if __name__ == "__main__":
    main()
