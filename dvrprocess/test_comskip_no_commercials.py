import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import comchap
from common import tools


class ComskipNoCommercialsTest(unittest.TestCase):
    def test_invoker_recognizes_output_for_video_and_csv(self):
        invoker = tools.ComskipProcInvoker()
        for filename in ('input.mkv', 'input.csv'):
            for stream in ('stdout', 'stderr'):
                with self.subTest(filename=filename, stream=stream):
                    code = f'import sys; print("Commercials were not found.", file=sys.{stream}); sys.exit(1)'
                    with patch.object(invoker, '_find_filename_in_arguments', return_value=filename):
                        result = invoker._run([sys.executable, '-c', code, filename], {'check': True})
                    self.assertEqual(0, result)
                    self.assertTrue(result.no_commercials)

    def test_other_failures_remain_errors(self):
        invoker = tools.ComskipProcInvoker()
        for filename in ('input.mkv', 'input.csv'):
            with self.subTest(filename=filename):
                with self.assertRaises(subprocess.CalledProcessError):
                    invoker._run([sys.executable, '-c', 'import sys; sys.exit(1)', filename], {'check': True})

    def test_comchap_creates_empty_edl_and_succeeds(self):
        with tempfile.TemporaryDirectory() as workdir:
            infile = os.path.join(workdir, 'input.mkv')
            with open(infile, 'w'):
                pass
            with open(os.path.join(workdir, '.~input.edl'), 'w') as f:
                f.write('10\t20\t0\n')
            info = {'format': {'duration': '60'}}
            with patch.object(comchap.tools.comskip, 'run', return_value=tools.NO_COMMERCIALS), \
                    patch.object(comchap.common, 'has_chapters_from_source_media', return_value=(False, [])), \
                    patch.object(comchap.common, 'assert_not_transcoding', return_value=0), \
                    patch.object(comchap.common, 'write_mkv_tags'), \
                    patch.object(comchap, 'compute_comskip_ini_hash', return_value='hash'), \
                    patch.object(comchap, 'build_comskip_ini', return_value='comskip.ini'), \
                    patch.object(comchap, 'get_comskip_hwassist_options', return_value=[]), \
                    patch.object(comchap, 'get_comskip_audio_options', return_value=[]), \
                    patch.object(comchap.fsutil, 'match_owner_and_perm'), \
                    patch.object(comchap.tools.mkvpropedit, 'run'):
                result = comchap.do_comchap(infile, infile, comskipini='comskip.ini', workdir=workdir,
                                            input_info=info, delete_edl=False)
            self.assertEqual(0, result)
            self.assertEqual(0, os.path.getsize(os.path.join(workdir, 'input.edl')))

    def test_comchap_rejects_failure_or_missing_edl(self):
        for returncode, expected in ((1, 1), (0, 255)):
            with self.subTest(returncode=returncode), tempfile.TemporaryDirectory() as workdir:
                infile = os.path.join(workdir, 'input.mkv')
                info = {'format': {'duration': '60'}}
                with patch.object(comchap.tools.comskip, 'run', return_value=returncode), \
                        patch.object(comchap.common, 'has_chapters_from_source_media', return_value=(False, [])), \
                        patch.object(comchap, 'compute_comskip_ini_hash', return_value='hash'), \
                        patch.object(comchap, 'build_comskip_ini', return_value='comskip.ini'), \
                        patch.object(comchap, 'get_comskip_hwassist_options', return_value=[]), \
                        patch.object(comchap, 'get_comskip_audio_options', return_value=[]):
                    result = comchap.do_comchap(infile, infile, comskipini='comskip.ini', workdir=workdir,
                                                modify_video=False, input_info=info)
                self.assertEqual(expected, result)