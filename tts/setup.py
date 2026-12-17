from setuptools import find_packages, setup

package_name = "tts"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools", "pocket-tts==3.3.0", "soxr>=1.1,<2", "sounddevice>=0.5.6,<0.6"],
    zip_safe=True,
    maintainer='Brianna-Alexandra Stan',
    maintainer_email='brianna.stan@icloud.com',
    description='ROS2 TTS package',
    license='MIT',
    entry_points={
        "console_scripts": [
            "tts = tts.tts_node:main",
        ],
    },
)
