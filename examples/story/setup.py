from glob import glob

from setuptools import setup

package_name = 'story'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Brianna-Alexandra Stan',
    maintainer_email='brianna.stan@icloud.com',
    description='Story task for the Gemini Live dialogue pipeline',
    license='MIT',
)
