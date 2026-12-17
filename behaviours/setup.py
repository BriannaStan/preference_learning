from setuptools import find_packages, setup

package_name = "behaviours"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer='Brianna-Alexandra Stan',
    maintainer_email='brianna.stan@icloud.com',
    description='ROS2 behaviours',
    license='MIT',
    entry_points={
        "console_scripts": [
            "speech_tree = behaviours.speech_tree:main",
        ],
    },)
