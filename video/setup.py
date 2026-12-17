from setuptools import setup

package_name = 'video'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools<80', 'numpy'],
    zip_safe=True,
    maintainer='Brianna-Alexandra Stan',
    maintainer_email='brianna.stan@icloud.com',
    description='RGB video capture and ZED gaze tracking',
    license='MIT',
    entry_points={
        'console_scripts': [
            'video_capture = video.video_capture:main',
            'gaze_node = video.gaze_node:main',
        ],
    },
)
